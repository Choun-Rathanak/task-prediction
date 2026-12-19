"""Step 6B — One-Time Held-Out Evaluation on taco_test.csv.

Strictly executes the locked Step 6A ensemble (v2_step6a_ens_stack_lr) ONCE:
  1. Refits the 4 winning branches on 100% of the 23,189 training rows,
     fitting all TF-IDF vectorizers, PCA, SVD, scalers, and base models strictly on train.
  2. Applies the locked Step 6A full-OOF Platt calibrators, L2 LR stacking meta-learner
     (8 cross-threshold calibrated logits, C=0.10), monotonicity enforcement (p2 <= p1),
     and locked median cutoffs (t1=0.50, t2=0.46) to taco_test.csv (N=2,494).
  3. Zero tuning, zero cutoff adjustment, zero re-runs based on test performance.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from lightgbm.basic import LGBMDeprecationWarning

    warnings.filterwarnings("ignore", category=LGBMDeprecationWarning)
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
    ARTIFACTS_DIR,
    BGE_EMBEDDINGS_PATH,
    CLASS_LABELS,
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    EXPECTED_TRAIN_ROWS,
    RANDOM_SEED,
    RESULTS_DIR,
    V2_FOLDS_NPY,
    V2_OOF_DIR,
    V2_TRACKER_CSV,
    _RAW_TO_3CLASS,
    clean_text_field,
    combine_ordinal_probas,
    compute_3class_metrics,
    enforce_ordinal_monotonicity,
    log_v2_experiment,
    make_dedup_key,
    predict_ordinal_cutoffs,
)
from src.v2_features import (
    V2_ALL_LOG1P_FEATURES,
    V2_DOMAIN_FEATURES,
    V2_STEP5_INTERACTION_FEATURES,
    add_v2_step5_interactions,
    build_v2_numeric_linear_pipeline,
    clean_text_for_tfidf,
    extract_v2_domain_features,
    load_v2_cached_features,
)

EPS = 1e-6
DENSE_SCALE = 0.5
_LR_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi) if b == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(p[mask])))
    return float(ece)


def make_l2_lr(c_val: float, max_iter: int = 1000) -> LogisticRegression:
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight=None,
            max_iter=max_iter,
            random_state=RANDOM_SEED,
        )
    return LogisticRegression(
        C=float(c_val),
        penalty="l2",
        solver="lbfgs",
        class_weight=None,
        max_iter=max_iter,
        random_state=RANDOM_SEED,
    )


def build_clean_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=10,
                    max_df=0.95,
                    max_features=20000,
                    sublinear_tf=True,
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


def compute_step5a_interactions_fixed(base_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 6 locked Step 5A interaction features deterministically (no test-based filtering)."""
    out = base_df[list(V2_DOMAIN_FEATURES)].astype(np.float64).copy()
    out["inter_constraint_graph_tree"] = out["max_constraint_log10"] * out["algo_graph_tree"]
    out["inter_constraint_dp_prob"] = out["max_constraint_log10"] * out["algo_dp_prob"]
    out["inter_constraint_queries_ds"] = out["max_constraint_log10"] * out["algo_queries_ds"]
    out["math_symbol_density"] = (
        out["count_le"] + out["count_ge"] + out["count_lt"] + out["count_gt"] + out["count_caret"]
    ) / np.maximum(out["desc_word_count"], 1.0)
    out["io_char_ratio"] = np.log1p(np.maximum(out["avg_input_chars"], 0.0)) - np.log1p(
        np.maximum(out["avg_output_chars"], 0.0)
    )
    out["has_any_mod"] = np.maximum(out["has_mod_1e9_7"], out["has_mod_998244353"])
    cols = list(V2_DOMAIN_FEATURES) + list(V2_STEP5_INTERACTION_FEATURES)
    out = out[cols]
    assert np.isfinite(out.to_numpy()).all(), "Non-finite values in 40-feature domain matrix!"
    return out


def apply_locked_platt(p1: np.ndarray, p2: np.ndarray, cal_params: dict) -> tuple[np.ndarray, np.ndarray]:
    assert cal_params["method"] == "platt"
    z1 = safe_logit(p1)
    z2 = safe_logit(p2)
    c1 = expit(float(cal_params["p1"]["a"]) * z1 + float(cal_params["p1"]["b"]))
    c2 = expit(float(cal_params["p2"]["a"]) * z2 + float(cal_params["p2"]["b"]))
    return enforce_ordinal_monotonicity(c1, c2)


def load_held_out_test_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load taco_test.csv (2,494 rows) with exact raw-text parity and cached test BGE embeddings."""
    full_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_clean_combined.csv", low_memory=False)
    raw_cls = full_df["problem_class"].fillna("").astype(str).str.strip().str.lower()
    full_df = full_df[raw_cls.isin(_RAW_TO_3CLASS)].copy()
    full_df["_raw_cls"] = raw_cls[raw_cls.isin(_RAW_TO_3CLASS)]
    full_df["title_raw"] = full_df["title"].fillna("").astype(str)
    full_df["description_raw"] = full_df["description"].fillna("").astype(str)
    full_df["title"] = full_df["title_raw"].map(clean_text_field)
    full_df["description"] = full_df["description_raw"].map(clean_text_field)
    full_df["_dedup_key"] = make_dedup_key(full_df["description"])
    full_df["_io_len"] = (
        full_df["sample_io"].fillna("[]").astype(str).map(lambda s: 0 if s.strip() == "[]" else len(s))
    )
    full_df["_title_len"] = full_df["title"].astype(str).str.len()
    full_df = full_df[~((full_df["description"].str.len() < 20) | (full_df["title"].str.len() < 2))].copy()
    full_df = full_df[full_df.groupby("_dedup_key")["_raw_cls"].transform("nunique") == 1].copy()
    full_df = (
        full_df.sort_values(by=["_io_len", "_title_len"], ascending=[False, False], kind="mergesort")
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .sort_index()
        .copy()
    )
    raw_lookup = full_df.set_index("_dedup_key")[["title_raw", "description_raw"]]

    test_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_test.csv", low_memory=False)
    test_df["_dedup_key"] = make_dedup_key(test_df["description"])
    test_df["title_raw"] = test_df["_dedup_key"].map(raw_lookup["title_raw"])
    test_df["description_raw"] = test_df["_dedup_key"].map(raw_lookup["description_raw"])
    assert test_df["title_raw"].isna().sum() == 0, "Missing title_raw in test lookup!"
    assert test_df["description_raw"].isna().sum() == 0, "Missing description_raw in test lookup!"

    test_df["title_clean_v2"] = test_df["title_raw"].map(clean_text_for_tfidf)
    test_df["description_clean_v2"] = test_df["description_raw"].map(clean_text_for_tfidf)

    y_test = (
        test_df["problem_class"].fillna("").astype(str).str.strip().str.lower().map(_RAW_TO_3CLASS).to_numpy(dtype=int)
    )
    assert len(test_df) == 2494, f"Expected 2494 test rows, got {len(test_df)}"

    X_test_bge = np.load(ARTIFACTS_DIR / "test_bge_head_tail.npy").astype(np.float32)
    assert X_test_bge.shape == (len(test_df), 768) and np.isfinite(X_test_bge).all()

    return test_df, y_test, X_test_bge


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    # Load locked Step 6A ensemble config and branch configs
    locked_cfg = json.loads((V2_OOF_DIR / "v2_step6a_ensemble_locked_config.json").read_text(encoding="utf-8"))
    assert locked_cfg["selected_ensemble_id"] == "v2_step6a_ens_stack_lr"
    spec = locked_cfg["locked_step6b_inference_spec"]
    branch_order = list(spec["branch_order"])
    assert branch_order == ["lr", "lgb", "svm", "mlp"]

    lr_cfg = json.loads((V2_OOF_DIR / "v2_step3_lr_best_config.json").read_text(encoding="utf-8"))
    lgb_cfg = json.loads((V2_OOF_DIR / "v2_step4_lgb_best_config.json").read_text(encoding="utf-8"))
    svm_cfg = json.loads((V2_OOF_DIR / "v2_step5_svm_best_config.json").read_text(encoding="utf-8"))
    mlp_cfg = json.loads((V2_OOF_DIR / "v2_step5_mlp_best_config.json").read_text(encoding="utf-8"))

    # 1. Load 100% training data (23,189 rows) & held-out taco_test.csv (2,494 rows)
    cached_train_df, feat_cols_34 = load_v2_cached_features()
    assert len(cached_train_df) == EXPECTED_TRAIN_ROWS
    assert feat_cols_34 == V2_DOMAIN_FEATURES
    y_train = cached_train_df["y_3class"].to_numpy(dtype=int)
    y1_train, y2_train = make_ordinal_targets(y_train)
    X_train_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    assert X_train_bge.shape == (EXPECTED_TRAIN_ROWS, 768) and np.isfinite(X_train_bge).all()

    test_df, y_test, X_test_bge = load_held_out_test_data()
    y1_test, y2_test = make_ordinal_targets(y_test)

    # Verify zero problem_id overlap between train and test
    train_pids = set(cached_train_df["problem_id"].astype(str))
    test_pids = set(test_df["_dedup_key"].map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]))
    assert len(train_pids.intersection(test_pids)) == 0, "Train/Test overlap detected!"

    print("=" * 92)
    print("STEP 6B — ONE-TIME HELD-OUT EVALUATION ON taco_test.csv (N=2,494)")
    print("=" * 92)
    print(f"Train rows : {len(cached_train_df):,} | Test rows : {len(test_df):,} | Train/Test overlap: 0")
    print(f"Locked Ensemble : {locked_cfg['selected_ensemble_id']} ({locked_cfg['selected_ensemble_label']})")
    print(f"Locked Cutoffs  : (t1, t2) = {spec['locked_cutoffs_median']}")

    # 2. Extract domain features (34 & 40) cleanly for train & test
    dom_train_34 = cached_train_df[V2_DOMAIN_FEATURES].astype(np.float64).copy()
    dom_train_40, _ = add_v2_step5_interactions(dom_train_34, corr_threshold=0.95)
    cols_40 = list(dom_train_40.columns)
    assert cols_40 == list(V2_DOMAIN_FEATURES) + list(V2_STEP5_INTERACTION_FEATURES)

    dom_test_34 = extract_v2_domain_features(test_df)
    dom_test_40 = compute_step5a_interactions_fixed(dom_test_34)

    # 3. Fit all shared feature transformers STRICTLY on 100% training data
    t_feat = time.perf_counter()
    print("\nFitting feature transformers strictly on 100% train (23,189 rows)...")
    tfidf_ct = build_clean_tfidf_ct()
    X_tr_tfidf = tfidf_ct.fit_transform(cached_train_df)
    X_te_tfidf = tfidf_ct.transform(test_df)

    num_pipe_34 = build_v2_numeric_linear_pipeline(V2_DOMAIN_FEATURES)
    X_tr_num34 = num_pipe_34.fit_transform(dom_train_34)
    X_te_num34 = num_pipe_34.transform(dom_test_34)

    num_pipe_40 = build_v2_numeric_linear_pipeline(cols_40)
    X_tr_num40 = num_pipe_40.fit_transform(dom_train_40)
    X_te_num40 = num_pipe_40.transform(dom_test_40)

    norm_bge = Normalizer(norm="l2")
    X_tr_bge_s = norm_bge.fit_transform(X_train_bge) * float(DENSE_SCALE)
    X_te_bge_s = norm_bge.transform(X_test_bge) * float(DENSE_SCALE)

    pca_128 = PCA(n_components=128, random_state=RANDOM_SEED)
    X_tr_pca = pca_128.fit_transform(X_train_bge).astype(np.float32)
    X_te_pca = pca_128.transform(X_test_bge).astype(np.float32)

    svd_64 = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
    X_tr_svd = svd_64.fit_transform(X_tr_tfidf).astype(np.float32)
    X_te_svd = svd_64.transform(X_te_tfidf).astype(np.float32)

    # Sparse matrices for LR (34 dom) and SVM (40 dom)
    X_tr_lr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(X_tr_num34), sparse.csr_matrix(X_tr_bge_s)], format="csr")
    X_te_lr = sparse.hstack([X_te_tfidf, sparse.csr_matrix(X_te_num34), sparse.csr_matrix(X_te_bge_s)], format="csr")

    X_tr_svm = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(X_tr_num40), sparse.csr_matrix(X_tr_bge_s)], format="csr")
    X_te_svm = sparse.hstack([X_te_tfidf, sparse.csr_matrix(X_te_num40), sparse.csr_matrix(X_te_bge_s)], format="csr")

    # Dense matrix for Step 4 LGB: [PCA(128), Domain(34), SVD(64)]
    imp_34 = SimpleImputer(strategy="median")
    D34_tr = imp_34.fit_transform(dom_train_34.to_numpy(dtype=np.float32)).astype(np.float32)
    D34_te = imp_34.transform(dom_test_34.to_numpy(dtype=np.float32)).astype(np.float32)
    lgb_feat_names = (
        [f"bge_pca_{i:02d}" for i in range(128)] + list(V2_DOMAIN_FEATURES) + [f"tfidf_svd_{i:02d}" for i in range(64)]
    )
    X_tr_lgb_df = pd.DataFrame(np.hstack([X_tr_pca, D34_tr, X_tr_svd]).astype(np.float32), columns=lgb_feat_names)
    X_te_lgb_df = pd.DataFrame(np.hstack([X_te_pca, D34_te, X_te_svd]).astype(np.float32), columns=lgb_feat_names)

    # Dense scaled matrix for Step 5 MLP: StandardScaler([PCA(128), SVD(64), log1p_counts(Domain40)])
    dom_tr_mlp = dom_train_40.copy()
    dom_te_mlp = dom_test_40.copy()
    for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
        dom_tr_mlp[c] = np.log1p(np.maximum(dom_tr_mlp[c].to_numpy(dtype=np.float64), 0.0))
        dom_te_mlp[c] = np.log1p(np.maximum(dom_te_mlp[c].to_numpy(dtype=np.float64), 0.0))
    imp_40 = SimpleImputer(strategy="median")
    D40_tr = imp_40.fit_transform(dom_tr_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
    D40_te = imp_40.transform(dom_te_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
    scaler_mlp = StandardScaler()
    X_tr_mlp = scaler_mlp.fit_transform(np.hstack([X_tr_pca, X_tr_svd, D40_tr]).astype(np.float32)).astype(np.float32)
    X_te_mlp = scaler_mlp.transform(np.hstack([X_te_pca, X_te_svd, D40_te]).astype(np.float32)).astype(np.float32)
    assert np.isfinite(X_tr_mlp).all() and np.isfinite(X_te_mlp).all()

    print(
        f"Transformers fit in {time.perf_counter() - t_feat:.1f}s | "
        f"TF-IDF={X_tr_tfidf.shape[1]:,} | LR={X_tr_lr.shape[1]:,} | SVM={X_tr_svm.shape[1]:,} | "
        f"LGB={X_tr_lgb_df.shape[1]} | MLP={X_tr_mlp.shape[1]}"
    )

    # 4. Refit all 4 winning branches ONCE on 100% training data
    # Fit PyTorch MLP FIRST before LightGBM/joblib OpenMP forks to avoid macOS OpenMP deadlock.
    train_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fit_times: dict[str, float] = {}

    # 4A. Step 5 MLP (isolated PyTorch-only subprocess to prevent macOS dual-libomp collision)
    t_b = time.perf_counter()
    mlp_epochs = int(round(float(np.median(mlp_cfg["hyperparameters"]["best_epochs_per_fold"]))))
    mlp_dropout = float(mlp_cfg["hyperparameters"]["dropout"])
    mlp_wd = float(mlp_cfg["hyperparameters"]["weight_decay"])
    mlp_bs = int(mlp_cfg["hyperparameters"]["batch_size"])
    Y_tr_mlp = np.column_stack([y1_train, y2_train]).astype(np.float32)

    worker_path = Path(__file__).resolve().parent / "_step6b_refit_mlp_worker.py"
    with tempfile.TemporaryDirectory() as tmpd:
        in_npz = Path(tmpd) / "mlp_in.npz"
        out_npz = Path(tmpd) / "mlp_out.npz"
        np.savez(in_npz, X_tr=X_tr_mlp, Y_tr=Y_tr_mlp, X_te=X_te_mlp)
        subprocess.run(
            [
                sys.executable,
                str(worker_path),
                "--in-npz",
                str(in_npz),
                "--out-npz",
                str(out_npz),
                "--dropout",
                str(mlp_dropout),
                "--weight-decay",
                str(mlp_wd),
                "--epochs",
                str(mlp_epochs),
                "--batch-size",
                str(mlp_bs),
                "--seed",
                str(RANDOM_SEED),
            ],
            check=True,
        )
        mlp_out = np.load(out_npz)
        tr_mlp_p = mlp_out["tr_probs"]
        te_mlp_p = mlp_out["te_probs"]
        mlp_dev = str(mlp_out["device"][0])

    train_raw["mlp"] = enforce_ordinal_monotonicity(tr_mlp_p[:, 0], tr_mlp_p[:, 1])
    test_raw["mlp"] = enforce_ordinal_monotonicity(te_mlp_p[:, 0], te_mlp_p[:, 1])
    fit_times["mlp"] = round(time.perf_counter() - t_b, 2)
    print(f"  [1/4] Refit Step 5 MLP (dropout={mlp_dropout}, wd={mlp_wd}, ep={mlp_epochs}, {mlp_dev}) in {fit_times['mlp']}s", flush=True)

    # 4B. Step 3 LR (C=0.30)
    t_b = time.perf_counter()
    c_lr = float(lr_cfg["hyperparameters"]["C"])
    lr1 = make_l2_lr(c_lr, max_iter=1000).fit(X_tr_lr, y1_train)
    lr2 = make_l2_lr(c_lr, max_iter=1000).fit(X_tr_lr, y2_train)
    train_raw["lr"] = (lr1.predict_proba(X_tr_lr)[:, 1], lr2.predict_proba(X_tr_lr)[:, 1])
    test_raw["lr"] = (lr1.predict_proba(X_te_lr)[:, 1], lr2.predict_proba(X_te_lr)[:, 1])
    fit_times["lr"] = round(time.perf_counter() - t_b, 2)
    print(f"  [2/4] Refit Step 3 LR  (C={c_lr}) in {fit_times['lr']}s", flush=True)

    # 4C. Step 4 LGB (locked CV median best iterations: p1=1987, p2=1919)
    t_b = time.perf_counter()
    lgb_hp = {
        k: v
        for k, v in lgb_cfg["hyperparameters"].items()
        if k not in ("early_stopping_rounds", "eval_metric", "reg_profile")
    }
    n_iter_p1 = int(lgb_cfg["best_iterations"]["p1_median"])
    n_iter_p2 = int(lgb_cfg["best_iterations"]["p2_median"])
    lgb1 = lgb.LGBMClassifier(**{**lgb_hp, "n_estimators": n_iter_p1}).fit(X_tr_lgb_df, y1_train)
    lgb2 = lgb.LGBMClassifier(**{**lgb_hp, "n_estimators": n_iter_p2}).fit(X_tr_lgb_df, y2_train)
    train_raw["lgb"] = (lgb1.predict_proba(X_tr_lgb_df)[:, 1], lgb2.predict_proba(X_tr_lgb_df)[:, 1])
    test_raw["lgb"] = (lgb1.predict_proba(X_te_lgb_df)[:, 1], lgb2.predict_proba(X_te_lgb_df)[:, 1])
    fit_times["lgb"] = round(time.perf_counter() - t_b, 2)
    print(f"  [3/4] Refit Step 4 LGB (n_est={n_iter_p1}/{n_iter_p2}) in {fit_times['lgb']}s", flush=True)

    # 4D. Step 5 SVM (C=0.20, dual=False, CalibratedClassifierCV(cv=3, sigmoid), mono-enforced)
    t_b = time.perf_counter()
    c_svm = float(svm_cfg["hyperparameters"]["C"])
    svm1 = CalibratedClassifierCV(
        estimator=LinearSVC(C=c_svm, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
        ensemble=True,
        n_jobs=1,
    ).fit(X_tr_svm, y1_train)
    svm2 = CalibratedClassifierCV(
        estimator=LinearSVC(C=c_svm, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
        ensemble=True,
        n_jobs=1,
    ).fit(X_tr_svm, y2_train)
    train_raw["svm"] = enforce_ordinal_monotonicity(
        svm1.predict_proba(X_tr_svm)[:, 1], svm2.predict_proba(X_tr_svm)[:, 1]
    )
    test_raw["svm"] = enforce_ordinal_monotonicity(
        svm1.predict_proba(X_te_svm)[:, 1], svm2.predict_proba(X_te_svm)[:, 1]
    )
    fit_times["svm"] = round(time.perf_counter() - t_b, 2)
    print(f"  [4/4] Refit Step 5 SVM (C={c_svm}, Calibrated cv=3) in {fit_times['svm']}s", flush=True)

    # 5. Apply LOCKED Step 6A Platt calibrators, L2 LR stacking meta-learner, monotonicity, and cutoffs
    cal_map = spec["per_branch_calibrators_full_oof"]
    tr_cal, te_cal = {}, {}
    for b in branch_order:
        tr_cal[b] = apply_locked_platt(train_raw[b][0], train_raw[b][1], cal_map[b])
        te_cal[b] = apply_locked_platt(test_raw[b][0], test_raw[b][1], cal_map[b])

    Z_tr = np.hstack(
        [
            np.column_stack([safe_logit(tr_cal[b][0]) for b in branch_order]),
            np.column_stack([safe_logit(tr_cal[b][1]) for b in branch_order]),
        ]
    )
    Z_te = np.hstack(
        [
            np.column_stack([safe_logit(te_cal[b][0]) for b in branch_order]),
            np.column_stack([safe_logit(te_cal[b][1]) for b in branch_order]),
        ]
    )

    stack_spec = spec["lr_stack_params_full_oof"]
    coef1 = np.asarray(stack_spec["coef1"], dtype=np.float64)
    int1 = float(stack_spec["intercept1"])
    coef2 = np.asarray(stack_spec["coef2"], dtype=np.float64)
    int2 = float(stack_spec["intercept2"])

    p1_tr_r = expit(Z_tr @ coef1 + int1)
    p2_tr_r = expit(Z_tr @ coef2 + int2)
    p1_te_r = expit(Z_te @ coef1 + int1)
    p2_te_r = expit(Z_te @ coef2 + int2)

    raw_te_mono_viols = int(np.sum(p2_te_r > p1_te_r))
    p1_tr_ens, p2_tr_ens = enforce_ordinal_monotonicity(p1_tr_r, p2_tr_r)
    p1_te_ens, p2_te_ens = enforce_ordinal_monotonicity(p1_te_r, p2_te_r)
    assert np.all(p2_te_ens <= p1_te_ens + 1e-12), "Test monotonicity violation!"

    t1_locked, t2_locked = float(spec["locked_cutoffs_median"][0]), float(spec["locked_cutoffs_median"][1])
    y_pred_train = predict_ordinal_cutoffs(p1_tr_ens, p2_tr_ens, t1_locked, t2_locked)
    y_pred_test = predict_ordinal_cutoffs(p1_te_ens, p2_te_ens, t1_locked, t2_locked)

    # 6. Compute final Train, 5-Fold CV Val (from Step 6A), and Held-Out Test metrics
    m_train = compute_3class_metrics(y_train, y_pred_train)
    m_test = compute_3class_metrics(y_test, y_pred_test)
    cv_res = locked_cfg["lr_stacking"]["result"]

    # Calibration diagnostics on held-out test
    te_ll_p1 = float(log_loss(y1_test, np.clip(p1_te_ens, 1e-7, 1.0 - 1e-7)))
    te_ll_p2 = float(log_loss(y2_test, np.clip(p2_te_ens, 1e-7, 1.0 - 1e-7)))
    te_br_p1 = float(brier_score_loss(y1_test, p1_te_ens))
    te_br_p2 = float(brier_score_loss(y2_test, p2_te_ens))
    te_ece_p1 = compute_ece(y1_test, p1_te_ens)
    te_ece_p2 = compute_ece(y2_test, p2_te_ens)

    # Per-class test Precision / Recall / F1 / Support + Confusion Matrix
    prec, rec, f1_cls, supp = precision_recall_fscore_support(
        y_test, y_pred_test, labels=CLASS_LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred_test, labels=CLASS_LABELS)

    # Individual branch diagnostic metrics on held-out test (using each branch's own locked median cutoffs)
    branch_test_diag = {}
    for b, bcfg in [("lr", lr_cfg), ("lgb", lgb_cfg), ("svm", svm_cfg), ("mlp", mlp_cfg)]:
        bt1, bt2 = float(bcfg["median_cutoffs"][0]), float(bcfg["median_cutoffs"][1])
        bp1, bp2 = enforce_ordinal_monotonicity(test_raw[b][0], test_raw[b][1])
        bpred = predict_ordinal_cutoffs(bp1, bp2, bt1, bt2)
        branch_test_diag[b] = {
            "exp_id": bcfg["exp_id"],
            "cutoffs": [bt1, bt2],
            **compute_3class_metrics(y_test, bpred),
        }

    # Print final summary table
    print("\n" + "=" * 92)
    print("FINAL SUMMARY TABLE: TRAIN (100% REFIT) / 5-FOLD CV VAL / HELD-OUT TEST (taco_test.csv)")
    print("=" * 92)
    summary_rows = [
        {
            "Split": "Train (100% Refit, N=23,189)",
            "Accuracy": m_train["accuracy"],
            "Macro F1": m_train["macro_f1"],
            "Medium F1": m_train["medium_f1"],
            "QWK": m_train["qwk"],
            "Severe Err %": m_train["severe_err_rate"] * 100.0,
        },
        {
            "Split": "5-Fold CV Val (Locked Step 6A)",
            "Accuracy": cv_res["val_accuracy"],
            "Macro F1": cv_res["val_macro_f1"],
            "Medium F1": cv_res["medium_f1"],
            "QWK": cv_res["qwk"],
            "Severe Err %": cv_res["severe_err_rate"] * 100.0,
        },
        {
            "Split": "Held-Out Test (taco_test.csv, N=2,494)",
            "Accuracy": m_test["accuracy"],
            "Macro F1": m_test["macro_f1"],
            "Medium F1": m_test["medium_f1"],
            "QWK": m_test["qwk"],
            "Severe Err %": m_test["severe_err_rate"] * 100.0,
        },
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(
        f"\nVal -> Test Macro F1 shift : {m_test['macro_f1'] - cv_res['val_macro_f1']:+.4f} "
        f"| Val -> Test Acc shift : {m_test['accuracy'] - cv_res['val_accuracy']:+.4f}"
    )
    print(
        f"Test Calibration           : LL=({te_ll_p1:.4f}, {te_ll_p2:.4f}) [mean {0.5*(te_ll_p1+te_ll_p2):.4f}] | "
        f"Brier=({te_br_p1:.4f}, {te_br_p2:.4f}) [mean {0.5*(te_br_p1+te_br_p2):.4f}] | "
        f"ECE=({te_ece_p1:.4f}, {te_ece_p2:.4f}) [mean {0.5*(te_ece_p1+te_ece_p2):.4f}] | "
        f"RawMonoViol={raw_te_mono_viols} -> Post=0"
    )

    print("\n--- Per-Class Held-Out Test Performance (N=2,494) ---")
    per_cls_df = pd.DataFrame(
        {
            "Class": CLASS_NAMES,
            "Support": [int(s) for s in supp],
            "Precision": prec,
            "Recall": rec,
            "F1": f1_cls,
        }
    )
    print(per_cls_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- Held-Out Test Confusion Matrix (Rows = True, Cols = Predicted) ---")
    cm_df = pd.DataFrame(cm, index=[f"True {c}" for c in CLASS_NAMES], columns=[f"Pred {c}" for c in CLASS_NAMES])
    cm_df["Row Total"] = cm.sum(axis=1)
    print(cm_df.to_string())

    print("\n--- Held-Out Test Confusion Matrix (Row-Normalized Recall %) ---")
    cm_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    cm_pct_df = pd.DataFrame(
        cm_pct, index=[f"True {c}" for c in CLASS_NAMES], columns=[f"Pred {c}" for c in CLASS_NAMES]
    )
    print(cm_pct_df.to_string(float_format=lambda x: f"{x:.2f}%"))

    print("\n--- Individual Refit Branch Diagnostics on Held-Out Test (Unadjusted Locked Cutoffs) ---")
    diag_rows = []
    for b in branch_order:
        d = branch_test_diag[b]
        diag_rows.append(
            {
                "Branch": f"{b.upper()} ({d['exp_id']})",
                "Cutoffs": str(d["cutoffs"]),
                "Test Acc": d["accuracy"],
                "Test Macro F1": d["macro_f1"],
                "Medium F1": d["medium_f1"],
                "QWK": d["qwk"],
                "Severe Err %": d["severe_err_rate"] * 100.0,
            }
        )
    print(pd.DataFrame(diag_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 7. Save test predictions, results JSON, and log to results/v2_experiment_tracker.csv
    test_cumul = np.column_stack([p1_te_ens, p2_te_ens]).astype(np.float32)
    test_probs_3c = combine_ordinal_probas(p1_te_ens, p2_te_ens).astype(np.float32)
    np.savez(
        V2_OOF_DIR / "v2_step6b_test_predictions.npz",
        y_test=y_test.astype(np.int32),
        y_pred_test=y_pred_test.astype(np.int32),
        cumul_test=test_cumul,
        probs_3c_test=test_probs_3c,
    )

    exp_id = "v2_step6b_final_test_stack_lr"
    tracker_df = pd.read_csv(V2_TRACKER_CSV)
    if (tracker_df["exp_id"] == exp_id).any():
        tracker_df[tracker_df["exp_id"] != exp_id].to_csv(V2_TRACKER_CSV, index=False)

    change_summary = (
        f"FINAL ONE-TIME HELD-OUT TEST (taco_test.csv, N=2494) of locked v2_step6a_ens_stack_lr "
        f"(4 branches refit on 100% of 23,189 train rows, locked Platt + 8-logit L2 LR stack C=0.10 + "
        f"cutoffs=({t1_locked:.2f},{t2_locked:.2f}), mono-enforced; "
        f"5-fold CV Val F1={cv_res['val_macro_f1']:.4f}±{cv_res['val_macro_f1_std']:.4f}, "
        f"Test Acc={m_test['accuracy']:.4f}, Test F1={m_test['macro_f1']:.4f}, "
        f"Med F1={m_test['medium_f1']:.4f}, QWK={m_test['qwk']:.4f}, Sev={m_test['severe_err_rate']*100:.2f}%)"
    )
    log_v2_experiment(
        exp_id=exp_id,
        branch="ensemble",
        change_summary=change_summary,
        train_macro_f1=m_train["macro_f1"],
        val_macro_f1=m_test["macro_f1"],
        val_macro_f1_std=0.0,
        medium_f1=m_test["medium_f1"],
        qwk=m_test["qwk"],
        severe_err_rate=m_test["severe_err_rate"],
        oof_probs=test_probs_3c,
        decision="keep",
        expected_len=len(y_test),
        extra_oof_arrays={"cumul": test_cumul},
    )

    results_json = {
        "exp_id": exp_id,
        "locked_step6a_ensemble": locked_cfg["selected_ensemble_id"],
        "locked_cutoffs": [t1_locked, t2_locked],
        "train_rows": int(len(cached_train_df)),
        "test_rows": int(len(test_df)),
        "train_test_overlap": 0,
        "folds_sha256": folds_sha_before,
        "branch_refit_times_sec": fit_times,
        "metrics_train_100pct_refit": m_train,
        "metrics_cv_val_locked_step6a": {
            "accuracy": cv_res["val_accuracy"],
            "macro_f1": cv_res["val_macro_f1"],
            "macro_f1_std": cv_res["val_macro_f1_std"],
            "medium_f1": cv_res["medium_f1"],
            "qwk": cv_res["qwk"],
            "severe_err_rate": cv_res["severe_err_rate"],
        },
        "metrics_held_out_test": {
            **m_test,
            "log_loss_p1": te_ll_p1,
            "log_loss_p2": te_ll_p2,
            "log_loss_mean": 0.5 * (te_ll_p1 + te_ll_p2),
            "brier_p1": te_br_p1,
            "brier_p2": te_br_p2,
            "brier_mean": 0.5 * (te_br_p1 + te_br_p2),
            "ece_p1": te_ece_p1,
            "ece_p2": te_ece_p2,
            "ece_mean": 0.5 * (te_ece_p1 + te_ece_p2),
            "raw_monotonicity_violations": raw_te_mono_viols,
            "post_monotonicity_violations": 0,
        },
        "per_class_test": {
            CLASS_NAMES[i]: {
                "support": int(supp[i]),
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1_cls[i]),
            }
            for i in range(3)
        },
        "confusion_matrix_test": cm.tolist(),
        "individual_branch_test_diagnostics": branch_test_diag,
    }
    out_json_path = RESULTS_DIR / "v2_step6b_final_test_results.json"
    out_json_path.write_text(json.dumps(results_json, indent=2), encoding="utf-8")

    folds_sha_after = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    assert folds_sha_before == folds_sha_after, "v2_cv_folds.npy modified!"

    print(f"\nSaved final results JSON : {out_json_path.relative_to(PROJECT_ROOT)}")
    print(f"Logged tracker row       : {exp_id} -> {V2_TRACKER_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Total runtime            : {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
