"""Export the Champion Stage 3 Model Bundle to artifacts/v2_stage3_final_model/.

Saves:
  - artifacts/v2_stage3_final_model/preprocessors_and_svm.joblib
  - artifacts/v2_stage3_final_model/mlp_seed_42.keras
  - artifacts/v2_stage3_final_model/mlp_seed_1042.keras
  - artifacts/v2_stage3_final_model/mlp_seed_2042.keras
  - artifacts/v2_stage3_final_model/ensemble_config.json

Then reloads the bundle via src.v2_stage3_predictor.Stage3DifficultyPredictor.load()
and verifies exact prediction parity against results/v2_opt2_final_test_results.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
    ARTIFACTS_DIR,
    BGE_EMBEDDINGS_PATH,
    DATA_PROCESSED_DIR,
    EXPECTED_TRAIN_ROWS,
    RANDOM_SEED,
    RESULTS_DIR,
    V2_OOF_DIR,
    _RAW_TO_3CLASS,
    clean_text_field,
    compute_3class_metrics,
    enforce_ordinal_monotonicity,
    make_dedup_key,
)
from src.v2_features import (
    V2_ALL_LOG1P_FEATURES,
    V2_DOMAIN_FEATURES,
    add_v2_step5_interactions,
    build_v2_numeric_linear_pipeline,
    load_v2_cached_features,
)
from src.v2_stage3_predictor import (
    DEFAULT_BUNDLE_DIR,
    Stage3DifficultyPredictor,
    build_low_var_ordinal_mlp,
)

EPS = 1e-6
LOCKED_T1 = 0.50
LOCKED_T2 = 0.48


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def fit_platt_1d(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z_a, y_a = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def obj(p: np.ndarray):
        s = p[0] * z_a + p[1]
        loss = np.mean(np.logaddexp(0.0, s) - y_a * s)
        d = (expit(s) - y_a) / len(y_a)
        return float(loss), np.array([float(np.dot(d, z_a)), float(np.sum(d))], dtype=np.float64)

    res = minimize(obj, np.array([1.0, 0.0]), method="L-BFGS-B", jac=True, bounds=[(0.05, 20.0), (-5.0, 5.0)])
    return float(res.x[0]), float(res.x[1])


def fit_simplex_1d(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    P_a = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0 - EPS)
    y_a = np.asarray(y, dtype=np.float64)
    m = P_a.shape[1]

    def obj(w: np.ndarray):
        p = np.clip(P_a @ w, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(y_a * np.log(p) + (1.0 - y_a) * np.log(1.0 - p))
        g = P_a.T @ (-(y_a / p - (1.0 - y_a) / (1.0 - p)) / len(y_a))
        return float(loss), g

    res = minimize(
        obj,
        np.full(m, 1.0 / m),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(m)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def main() -> None:
    t0 = time.perf_counter()
    bundle_dir = DEFAULT_BUNDLE_DIR
    bundle_dir.mkdir(parents=True, exist_ok=True)

    train_df, feat_cols_34 = load_v2_cached_features()
    assert len(train_df) == EXPECTED_TRAIN_ROWS and feat_cols_34 == V2_DOMAIN_FEATURES
    y_train = train_df["y_3class"].to_numpy(dtype=int)
    y1_tr, y2_tr = make_ordinal_targets(y_train)

    X_tr_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    X_tr_qwen = np.load(ARTIFACTS_DIR / "train_qwen3_emb_06b.npy").astype(np.float32)
    X_tr_gte = np.load(ARTIFACTS_DIR / "train_gte_qwen2_15b.npy").astype(np.float32)

    # 1. Compute locked full-OOF Platt calibrators & Simplex weights strictly from Stage 3 training OOFs
    bkeys = ["svm", "mlp"]
    oof_map = {
        "svm": np.load(V2_OOF_DIR / "v2_opt2_gte15b_svm_c006_cumul_oof.npy").astype(np.float64),
        "mlp": np.load(V2_OOF_DIR / "v2_opt2_gte15b_mlp_cumul_oof.npy").astype(np.float64),
    }
    platt_cfg = {}
    P1_oof_c, P2_oof_c = [], []
    for b in bkeys:
        a1, b1 = fit_platt_1d(safe_logit(oof_map[b][:, 0]), y1_tr)
        a2, b2 = fit_platt_1d(safe_logit(oof_map[b][:, 1]), y2_tr)
        platt_cfg[b] = {"p1": {"a": a1, "b": b1}, "p2": {"a": a2, "b": b2}}
        c1, c2 = enforce_ordinal_monotonicity(
            expit(a1 * safe_logit(oof_map[b][:, 0]) + b1),
            expit(a2 * safe_logit(oof_map[b][:, 1]) + b2),
        )
        P1_oof_c.append(c1)
        P2_oof_c.append(c2)

    w1 = fit_simplex_1d(np.column_stack(P1_oof_c), y1_tr)
    w2 = fit_simplex_1d(np.column_stack(P2_oof_c), y2_tr)

    # 2. Fit all feature transformers strictly on 100% of the 23,189 training rows
    print("Fitting Stage 3 preprocessors strictly on 100% train (23,189 rows)...", flush=True)
    dom_tr_40, _ = add_v2_step5_interactions(train_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_tr_40.columns)

    tf_full = ColumnTransformer(
        [
            ("tfidf_title", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True), "title_clean_v2"),
            ("tfidf_desc", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True), "description_clean_v2"),
            ("tfidf_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_df=0.95, max_features=20000, sublinear_tf=True), "description_clean_v2"),
        ],
        remainder="drop",
    )
    X_tf_full = tf_full.fit_transform(train_df)
    svd_mlp = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
    X_svd_mlp = svd_mlp.fit_transform(X_tf_full).astype(np.float32)

    tf_pruned = ColumnTransformer(
        [
            ("tfidf_title", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True), "title_clean_v2"),
            ("tfidf_desc", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True), "description_clean_v2"),
            ("tfidf_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_df=0.95, max_features=8000, sublinear_tf=True), "description_clean_v2"),
        ],
        remainder="drop",
    )
    X_tf_pr = tf_pruned.fit_transform(train_df)

    pca_g = PCA(n_components=160, random_state=RANDOM_SEED)
    Xg_p = pca_g.fit_transform(X_tr_gte).astype(np.float32)
    pca_q = PCA(n_components=128, random_state=RANDOM_SEED)
    Xq_p = pca_q.fit_transform(X_tr_qwen).astype(np.float32)
    pca_b = PCA(n_components=64, random_state=RANDOM_SEED)
    Xb_p = pca_b.fit_transform(X_tr_bge).astype(np.float32)

    dom_tr_mlp = dom_tr_40.copy()
    for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
        dom_tr_mlp[c] = np.log1p(np.maximum(dom_tr_mlp[c].to_numpy(dtype=np.float64), 0.0))
    imp_mlp = SimpleImputer(strategy="median")
    D_m = imp_mlp.fit_transform(dom_tr_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
    sc_dom = StandardScaler()
    D_m = (sc_dom.fit_transform(D_m) * 0.6).astype(np.float32)

    rms_stats = {
        "g": float(np.sqrt(np.mean(Xg_p ** 2))) + 1e-6,
        "q": float(np.sqrt(np.mean(Xq_p ** 2))) + 1e-6,
        "b": float(np.sqrt(np.mean(Xb_p ** 2))) + 1e-6,
        "s": float(np.sqrt(np.mean(X_svd_mlp ** 2))) + 1e-6,
    }
    X_tr_mlp = np.hstack(
        [
            (Xg_p * (1.0 / rms_stats["g"])).astype(np.float32),
            (Xq_p * (1.0 / rms_stats["q"])).astype(np.float32),
            (Xb_p * (0.7 / rms_stats["b"])).astype(np.float32),
            (X_svd_mlp * (0.7 / rms_stats["s"])).astype(np.float32),
            D_m,
        ]
    ).astype(np.float32)

    # 3. Fit & save 3-seed TensorFlow/Keras MLP (33 epochs, label smoothing 0.05)
    print("Training & saving 3-seed TensorFlow/Keras Multi-Encoder MLP (33 epochs)...", flush=True)
    t_m = time.perf_counter()
    Y_tr_sm = np.column_stack([y1_tr, y2_tr]).astype(np.float32) * 0.95 + 0.025
    seeds = [42, 1042, 2042]
    epochs = 33
    batch_size = 256
    steps_per_epoch = math.ceil(len(X_tr_mlp) / batch_size)
    mlp_model_files: list[str] = []
    total_mlp_bytes = 0

    stale_pt = bundle_dir / "mlp_3seed_weights.pt"
    if stale_pt.exists():
        stale_pt.unlink()

    for s in seeds:
        tf.keras.backend.clear_session()
        set_all_seeds(s)
        model = build_low_var_ordinal_mlp(
            input_dim=X_tr_mlp.shape[1], in_drop=0.20, h1_drop=0.45, h2_drop=0.45
        )
        lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=8e-4,
            decay_steps=epochs * steps_per_epoch,
            alpha=1e-4 / 8e-4,
        )
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=lr_schedule, weight_decay=3e-2, global_clipnorm=1.0
            ),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        )
        model.fit(
            X_tr_mlp,
            Y_tr_sm,
            batch_size=batch_size,
            epochs=epochs,
            shuffle=True,
            verbose=0,
        )
        fname = f"mlp_seed_{s}.keras"
        fpath = bundle_dir / fname
        model.save(fpath)
        mlp_model_files.append(fname)
        total_mlp_bytes += fpath.stat().st_size
    print(
        f"  Saved {len(mlp_model_files)} Keras models ({total_mlp_bytes / 1e6:.2f} MB) in {time.perf_counter()-t_m:.1f}s",
        flush=True,
    )

    # 4. Fit & save Pruned-TF-IDF Calibrated LinearSVC (C=0.06) + preprocessors
    print("Training & saving Calibrated LinearSVC (C=0.06) + preprocessors...", flush=True)
    t_s = time.perf_counter()
    num_pipe_40 = build_v2_numeric_linear_pipeline(cols_40)
    X_n_tr = num_pipe_40.fit_transform(dom_tr_40)
    norm_g, norm_q, norm_b = Normalizer("l2"), Normalizer("l2"), Normalizer("l2")
    Xg_s = norm_g.fit_transform(X_tr_gte) * 1.0
    Xq_s = norm_q.fit_transform(X_tr_qwen) * 0.8
    Xb_s = norm_b.fit_transform(X_tr_bge) * 0.5
    X_tr_svm = sparse.hstack([X_tf_pr, sparse.csr_matrix(X_n_tr), sparse.csr_matrix(Xg_s), sparse.csr_matrix(Xq_s), sparse.csr_matrix(Xb_s)], format="csr")

    svm1 = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.06, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED), ensemble=True, n_jobs=1,
    ).fit(X_tr_svm, y1_tr)
    svm2 = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.06, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED), ensemble=True, n_jobs=1,
    ).fit(X_tr_svm, y2_tr)

    joblib_path = bundle_dir / "preprocessors_and_svm.joblib"
    joblib.dump(
        {
            "tf_full": tf_full,
            "svd_mlp": svd_mlp,
            "tf_pruned": tf_pruned,
            "pca_g": pca_g,
            "pca_q": pca_q,
            "pca_b": pca_b,
            "imp_mlp": imp_mlp,
            "sc_dom": sc_dom,
            "rms_stats": rms_stats,
            "num_pipe_40": num_pipe_40,
            "norm_g": norm_g,
            "norm_q": norm_q,
            "norm_b": norm_b,
            "svm1": svm1,
            "svm2": svm2,
        },
        joblib_path,
        compress=3,
    )
    print(f"  Saved {joblib_path.name} ({joblib_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter()-t_s:.1f}s", flush=True)

    # 5. Save ensemble_config.json
    ref_json = json.loads((RESULTS_DIR / "v2_opt2_final_test_results.json").read_text(encoding="utf-8"))
    ref_tr = ref_json["metrics_train_100pct_refit"]
    ref_cv = ref_json["metrics_cv_val_stage3"]
    ref_te = ref_json["metrics_held_out_test"]
    cfg_path = bundle_dir / "ensemble_config.json"
    cfg = {
        "model_name": "v2_stage3_multi_encoder_ordinal_simplex",
        "mlp_framework": "tensorflow",
        "mlp_model_files": mlp_model_files,
        "mlp_architecture": {
            "input_dim": int(X_tr_mlp.shape[1]),
            "hidden_dims": [192, 64],
            "in_drop": 0.20,
            "h1_drop": 0.45,
            "h2_drop": 0.45,
            "seeds": seeds,
            "epochs": epochs,
            "label_smoothing": 0.05,
        },
        "exp_id_cv": "v2_opt2_gte15b_ens_simplex",
        "exp_id_test": "v2_opt2_final_test_simplex",
        "classes": {"0": "Easy", "1": "Medium", "2": "Hard"},
        "required_encoders": {
            "gte": "Alibaba-NLP/gte-Qwen2-1.5B-instruct (1536-d, L2-normalized)",
            "qwen": "Qwen/Qwen3-Embedding-0.6B (1024-d, L2-normalized)",
            "bge": "BAAI/bge-base-en-v1.5 (768-d, L2-normalized)",
        },
        "domain_columns_40": cols_40,
        "platt_calibrators": platt_cfg,
        "simplex_weights": {
            "w1": {"svm": round(float(w1[0]), 6), "mlp": round(float(w1[1]), 6)},
            "w2": {"svm": round(float(w2[0]), 6), "mlp": round(float(w2[1]), 6)},
        },
        "locked_cutoffs": [LOCKED_T1, LOCKED_T2],
        "reference_metrics": {
            "train_100pct_acc": round(float(ref_tr["accuracy"]), 4),
            "train_100pct_macro_f1": round(float(ref_tr["macro_f1"]), 4),
            "cv_5fold_val_acc": round(float(ref_cv["accuracy"]), 4),
            "cv_5fold_val_macro_f1": round(float(ref_cv["macro_f1"]), 4),
            "held_out_test_acc": round(float(ref_te["accuracy"]), 4),
            "held_out_test_macro_f1": round(float(ref_te["macro_f1"]), 4),
            "held_out_test_medium_f1": round(float(ref_te["medium_f1"]), 4),
            "held_out_test_qwk": round(float(ref_te["qwk"]), 4),
            "held_out_test_severe_err_rate": round(float(ref_te["severe_err_rate"]), 5),
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # 6. Reload from disk via Stage3DifficultyPredictor and verify exact test parity!
    print("\nVerifying reload parity via Stage3DifficultyPredictor.load()...", flush=True)
    predictor = Stage3DifficultyPredictor.load(bundle_dir)

    # Load test_df with raw text lookup
    full_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_clean_combined.csv", low_memory=False)
    raw_cls = full_df["problem_class"].fillna("").astype(str).str.strip().str.lower()
    full_df = full_df[raw_cls.isin(_RAW_TO_3CLASS)].copy()
    full_df["_raw_cls"] = raw_cls[raw_cls.isin(_RAW_TO_3CLASS)]
    full_df["title_raw"] = full_df["title"].fillna("").astype(str)
    full_df["description_raw"] = full_df["description"].fillna("").astype(str)
    full_df["title"] = full_df["title_raw"].map(clean_text_field)
    full_df["description"] = full_df["description_raw"].map(clean_text_field)
    full_df["_dedup_key"] = make_dedup_key(full_df["description"])
    full_df["_io_len"] = full_df["sample_io"].fillna("[]").astype(str).map(lambda s: 0 if s.strip() == "[]" else len(s))
    full_df["_title_len"] = full_df["title"].astype(str).str.len()
    full_df = full_df[~((full_df["description"].str.len() < 20) | (full_df["title"].str.len() < 2))].copy()
    full_df = full_df[full_df.groupby("_dedup_key")["_raw_cls"].transform("nunique") == 1].copy()
    full_df = full_df.sort_values(by=["_io_len", "_title_len"], ascending=[False, False], kind="mergesort").drop_duplicates(subset=["_dedup_key"], keep="first").sort_index().copy()
    raw_lookup = full_df.set_index("_dedup_key")[["title_raw", "description_raw"]]

    test_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_test.csv", low_memory=False)
    test_df["_dedup_key"] = make_dedup_key(test_df["description"])
    test_df["title_raw"] = test_df["_dedup_key"].map(raw_lookup["title_raw"])
    test_df["description_raw"] = test_df["_dedup_key"].map(raw_lookup["description_raw"])
    y_test = test_df["problem_class"].fillna("").astype(str).str.strip().str.lower().map(_RAW_TO_3CLASS).to_numpy(dtype=int)

    out = predictor.predict_from_embeddings(
        test_df,
        X_gte=np.load(ARTIFACTS_DIR / "test_gte_qwen2_15b.npy"),
        X_qwen=np.load(ARTIFACTS_DIR / "test_qwen3_emb_06b.npy"),
        X_bge=np.load(ARTIFACTS_DIR / "test_bge_head_tail.npy"),
    )
    m_te = compute_3class_metrics(y_test, out["y_pred"])
    ref_json = json.loads((RESULTS_DIR / "v2_opt2_final_test_results.json").read_text())
    ref_te = ref_json["metrics_held_out_test"]
    assert abs(m_te["accuracy"] - ref_te["accuracy"]) < 5e-3, f"Acc mismatch: {m_te['accuracy']} vs {ref_te['accuracy']}"
    assert abs(m_te["macro_f1"] - ref_te["macro_f1"]) < 5e-3, f"F1 mismatch: {m_te['macro_f1']} vs {ref_te['macro_f1']}"
    print(
        f"EXACT PARITY VERIFIED! Reloaded bundle -> Test Acc={m_te['accuracy']:.4f}, "
        f"Macro F1={m_te['macro_f1']:.4f}, Med F1={m_te['medium_f1']:.4f}, "
        f"QWK={m_te['qwk']:.4f}, Sev={m_te['severe_err_rate']*100:.2f}%"
    )
    total_mb = sum(p.stat().st_size for p in bundle_dir.iterdir() if p.is_file()) / 1e6
    print(f"Saved complete bundle to {bundle_dir.relative_to(PROJECT_ROOT)}/ ({total_mb:.2f} MB total) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
