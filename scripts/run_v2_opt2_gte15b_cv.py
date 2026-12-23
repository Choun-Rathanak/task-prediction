"""Option 2 (Pure 3-Class) — Master Locked 5-Fold CV Runner with [gte-Qwen2-1.5B + Qwen3-0.6B + BGE].

Prerequisites:
  Run notebooks/19_colab_gte_qwen2_embeddings.ipynb on Google Colab T4 and place:
    - task-prediction/artifacts/train_gte_qwen2_15b.npy
    - task-prediction/artifacts/train_gte_qwen2_15b_meta.json

Runs strictly on the locked 3-class 5-fold CV (NEVER touches taco_test.csv):
  1. Invokes run_v2_opt2_gte15b_mlp.py in an isolated TensorFlow process
  2. Runs Option 2 Low-Var Pruned-TF-IDF Calibrated LinearSVC with [1.0*gte1.5B + 0.8*Qwen3 + 0.5*BGE]
  3. Runs Option 2 Low-Var Extra-Trees LightGBM with [PCA(gte1.5B,160) + PCA(Qwen3,128) + PCA(BGE,64) + SVD(64) + 40 Domain]
  4. Runs Strict 2-Level Nested-CV Platt-Calibrated Non-Negative Simplex Ensemble with exact End-to-End Train-Val Gap
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import Normalizer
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
    EXPECTED_TRAIN_ROWS,
    N_SPLITS,
    RANDOM_SEED,
    V2_FOLDS_NPY,
    V2_OOF_DIR,
    V2_TRACKER_CSV,
    combine_ordinal_probas,
    enforce_ordinal_monotonicity,
    evaluate_cv_predictions,
    iter_v2_folds,
    load_v2_folds,
    log_v2_experiment,
    predict_ordinal_cutoffs,
    tune_ordinal_cutoffs_grid,
    verify_v2_folds,
)
from src.v2_features import (
    V2_DOMAIN_FEATURES,
    add_v2_step5_interactions,
    build_v2_numeric_linear_pipeline,
    load_v2_cached_features,
)

GTE_EMB_PATH = ARTIFACTS_DIR / "train_gte_qwen2_15b.npy"
GTE_META_PATH = ARTIFACTS_DIR / "train_gte_qwen2_15b_meta.json"
QWEN_EMB_PATH = ARTIFACTS_DIR / "train_qwen3_emb_06b.npy"
EPS = 1e-6
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def build_pruned_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=2000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=10000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_df=0.95, max_features=8000, sublinear_tf=True
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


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


def main() -> None:
    t_total = time.perf_counter()
    if not GTE_EMB_PATH.exists():
        raise FileNotFoundError(
            f"Missing {GTE_EMB_PATH}. Run notebooks/19_colab_gte_qwen2_embeddings.ipynb on Colab T4 "
            "and place train_gte_qwen2_15b.npy in task-prediction/artifacts/ first."
        )

    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS and feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_gte = np.load(GTE_EMB_PATH).astype(np.float32)
    assert X_gte.shape[0] == EXPECTED_TRAIN_ROWS and X_gte.ndim == 2 and np.isfinite(X_gte).all()
    if GTE_META_PATH.exists():
        gmeta = json.loads(GTE_META_PATH.read_text(encoding="utf-8"))
        pid_sha = hashlib.sha256("\n".join(cached_df["problem_id"].astype(str)).encode("utf-8")).hexdigest()
        assert gmeta.get("problem_id_sha256") == pid_sha, "gte-Qwen2-1.5B problem_id SHA-256 mismatch!"

    X_qwen = np.load(QWEN_EMB_PATH).astype(np.float32)
    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)

    # 1. Run isolated TensorFlow MLP FIRST
    mlp_npz = V2_OOF_DIR / "v2_opt2_gte15b_mlp_fold_probs.npz"
    if not mlp_npz.exists():
        print("=== Step 1/4: Running Option 2 Multi-Encoder MLP (isolated TensorFlow process) ===", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "run_v2_opt2_gte15b_mlp.py")], check=True)
    else:
        print(f"=== Step 1/4: Reusing cached {mlp_npz.name} ===", flush=True)

    dom_40_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_40_df.columns)
    X_dom_40 = dom_40_df.to_numpy(dtype=np.float32)

    # 2. Build in-fold pruned TF-IDF + [gte1.5B + Qwen3 + BGE] + 40 Domain matrices
    print("\n=== Step 2/4: Building Leak-Free In-Fold Multi-Encoder Matrices ===", flush=True)
    svm_folds, lgb_folds = [], []
    lgb_feat_names = (
        [f"gte_pca_{i:03d}" for i in range(160)]
        + [f"qwen_pca_{i:03d}" for i in range(128)]
        + [f"bge_pca_{i:02d}" for i in range(64)]
        + cols_40
        + [f"tfidf_svd_{i:02d}" for i in range(64)]
    )
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        tf = time.perf_counter()
        df_tr, df_va = cached_df.iloc[tr_idx], cached_df.iloc[va_idx]
        tf_ct = build_pruned_tfidf_ct()
        X_tf_tr, X_tf_va = tf_ct.fit_transform(df_tr), tf_ct.transform(df_va)

        np40 = build_v2_numeric_linear_pipeline(cols_40)
        X_n_tr, X_n_va = np40.fit_transform(dom_40_df.iloc[tr_idx]), np40.transform(dom_40_df.iloc[va_idx])

        ng = Normalizer(norm="l2")
        Xg_tr_s, Xg_va_s = ng.fit_transform(X_gte[tr_idx]) * 1.0, ng.transform(X_gte[va_idx]) * 1.0
        nq = Normalizer(norm="l2")
        Xq_tr_s, Xq_va_s = nq.fit_transform(X_qwen[tr_idx]) * 0.8, nq.transform(X_qwen[va_idx]) * 0.8
        nb = Normalizer(norm="l2")
        Xb_tr_s, Xb_va_s = nb.fit_transform(X_bge[tr_idx]) * 0.5, nb.transform(X_bge[va_idx]) * 0.5

        X_tr_svm = sparse.hstack(
            [X_tf_tr, sparse.csr_matrix(X_n_tr), sparse.csr_matrix(Xg_tr_s), sparse.csr_matrix(Xq_tr_s), sparse.csr_matrix(Xb_tr_s)],
            format="csr",
        )
        X_va_svm = sparse.hstack(
            [X_tf_va, sparse.csr_matrix(X_n_va), sparse.csr_matrix(Xg_va_s), sparse.csr_matrix(Xq_va_s), sparse.csr_matrix(Xb_va_s)],
            format="csr",
        )
        svm_folds.append({"tr_idx": tr_idx, "va_idx": va_idx, "X_tr": X_tr_svm, "X_va": X_va_svm})

        pca_g = PCA(n_components=160, random_state=RANDOM_SEED)
        Xg_p_tr, Xg_p_va = pca_g.fit_transform(X_gte[tr_idx]).astype(np.float32), pca_g.transform(X_gte[va_idx]).astype(np.float32)
        pca_q = PCA(n_components=128, random_state=RANDOM_SEED)
        Xq_p_tr, Xq_p_va = pca_q.fit_transform(X_qwen[tr_idx]).astype(np.float32), pca_q.transform(X_qwen[va_idx]).astype(np.float32)
        pca_b = PCA(n_components=64, random_state=RANDOM_SEED)
        Xb_p_tr, Xb_p_va = pca_b.fit_transform(X_bge[tr_idx]).astype(np.float32), pca_b.transform(X_bge[va_idx]).astype(np.float32)
        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        Xs_tr, Xs_va = svd.fit_transform(X_tf_tr).astype(np.float32), svd.transform(X_tf_va).astype(np.float32)
        imp = SimpleImputer(strategy="median")
        D_tr, D_va = imp.fit_transform(X_dom_40[tr_idx]).astype(np.float32), imp.transform(X_dom_40[va_idx]).astype(np.float32)

        lgb_folds.append(
            {
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "X_tr": pd.DataFrame(np.hstack([Xg_p_tr, Xq_p_tr, Xb_p_tr, D_tr, Xs_tr]).astype(np.float32), columns=lgb_feat_names),
                "X_va": pd.DataFrame(np.hstack([Xg_p_va, Xq_p_va, Xb_p_va, D_va, Xs_va]).astype(np.float32), columns=lgb_feat_names),
            }
        )
        print(f"  Fold {k}: SVM={X_tr_svm.shape[1]:,}, LGB={len(lgb_feat_names)} ({time.perf_counter()-tf:.1f}s)", flush=True)

    # 3A. Option 2 Low-Var Pruned SVM Sweep (C in {0.02, 0.04, 0.06})
    print("\n=== Step 3A/4: Option 2 Low-Var Pruned SVM Sweep (Target Gap <= 0.10) ===", flush=True)
    svm_records, svm_arts = [], {}
    for c_val in [0.02, 0.04, 0.06]:
        eid = f"v2_opt2_gte15b_svm_c{int(round(c_val*100)):03d}"
        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        tr_p1_l, tr_p2_l, tr_y_l = [], [], []
        for k, fm in enumerate(svm_folds):
            tr_idx, va_idx = fm["tr_idx"], fm["va_idx"]
            y_tr = y_3class[tr_idx]
            y1_tr, y2_tr = make_ordinal_targets(y_tr)
            cal1 = CalibratedClassifierCV(
                estimator=LinearSVC(C=c_val, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED + k),
                ensemble=True,
                n_jobs=3,
            ).fit(fm["X_tr"], y1_tr)
            cal2 = CalibratedClassifierCV(
                estimator=LinearSVC(C=c_val, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED + k),
                ensemble=True,
                n_jobs=3,
            ).fit(fm["X_tr"], y2_tr)
            p1_va, p2_va = enforce_ordinal_monotonicity(cal1.predict_proba(fm["X_va"])[:, 1], cal2.predict_proba(fm["X_va"])[:, 1])
            p1_tr, p2_tr = enforce_ordinal_monotonicity(cal1.predict_proba(fm["X_tr"])[:, 1], cal2.predict_proba(fm["X_tr"])[:, 1])
            p1_oof[va_idx], p2_oof[va_idx] = p1_va, p2_va
            tr_p1_l.append(p1_tr)
            tr_p2_l.append(p2_tr)
            tr_y_l.append(y_tr)

        tr_preds, va_preds = [], []
        for k, fm in enumerate(svm_folds):
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_oof[fm["tr_idx"]], p2_oof[fm["tr_idx"]], y_3class[fm["tr_idx"]], T1_GRID, T2_GRID)
            tr_preds.append(predict_ordinal_cutoffs(tr_p1_l[k], tr_p2_l[k], t1_k, t2_k))
            va_preds.append(predict_ordinal_cutoffs(p1_oof[fm["va_idx"]], p2_oof[fm["va_idx"]], t1_k, t2_k))
        res = evaluate_cv_predictions(y_3class, folds, tr_y_l, tr_preds, va_preds)
        svm_records.append({"exp_id": eid, "C": c_val, **res})
        svm_arts[eid] = {"cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32), "probs_3c": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32), "tr_p1": tr_p1_l, "tr_p2": tr_p2_l}
        print(f"  [{eid}] TrF1={res['train_macro_f1']:.4f} VaF1={res['val_macro_f1']:.4f}±{res['val_macro_f1_std']:.4f} Med={res['medium_f1']:.4f} Gap={res['train_val_gap']:.4f} QWK={res['qwk']:.4f} Sev={res['severe_err_rate']*100:.2f}%", flush=True)

    in_b = [r for r in svm_records if r["train_val_gap"] <= 0.10]
    svm_win = max(in_b, key=lambda r: r["val_macro_f1"]) if in_b else min(svm_records, key=lambda r: r["train_val_gap"])
    print(f"  >>> Option 2 SVM Winner: {svm_win['exp_id']} (VaF1={svm_win['val_macro_f1']:.4f}, Gap={svm_win['train_val_gap']:.4f})", flush=True)

    # 3B. Option 2 Low-Var Extra-Trees LGB
    print("\n=== Step 3B/4: Option 2 Low-Var Extra-Trees LGB ===", flush=True)
    lgb_params = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "extra_trees": True, "path_smooth": 20.0, "max_depth": 4, "num_leaves": 12,
        "min_child_samples": 120, "colsample_bytree": 0.15, "subsample": 0.8, "subsample_freq": 1,
        "reg_lambda": 35.0, "reg_alpha": 5.0, "min_split_gain": 0.05, "learning_rate": 0.03,
        "n_estimators": 2000, "random_state": RANDOM_SEED, "n_jobs": -1, "verbose": -1,
    }
    p1_lgb = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    p2_lgb = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    lgb_tr_p1, lgb_tr_p2, lgb_tr_y = [], [], []
    for k, fm in enumerate(lgb_folds):
        tr_idx, va_idx = fm["tr_idx"], fm["va_idx"]
        y_tr_all = y_3class[tr_idx]
        fit_loc, es_loc = train_test_split(np.arange(len(y_tr_all)), test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k)
        y1_f, y2_f = make_ordinal_targets(y_tr_all[fit_loc])
        y1_e, y2_e = make_ordinal_targets(y_tr_all[es_loc])
        c1 = lgb.LGBMClassifier(**lgb_params).fit(fm["X_tr"].iloc[fit_loc], y1_f, eval_set=[(fm["X_tr"].iloc[es_loc], y1_e)], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        c2 = lgb.LGBMClassifier(**lgb_params).fit(fm["X_tr"].iloc[fit_loc], y2_f, eval_set=[(fm["X_tr"].iloc[es_loc], y2_e)], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        p1_tr, p2_tr = enforce_ordinal_monotonicity(c1.predict_proba(fm["X_tr"])[:, 1], c2.predict_proba(fm["X_tr"])[:, 1])
        p1_va, p2_va = enforce_ordinal_monotonicity(c1.predict_proba(fm["X_va"])[:, 1], c2.predict_proba(fm["X_va"])[:, 1])
        p1_lgb[va_idx], p2_lgb[va_idx] = p1_va, p2_va
        lgb_tr_p1.append(p1_tr)
        lgb_tr_p2.append(p2_tr)
        lgb_tr_y.append(y_tr_all)

    tr_preds, va_preds = [], []
    for k, fm in enumerate(lgb_folds):
        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_lgb[fm["tr_idx"]], p2_lgb[fm["tr_idx"]], y_3class[fm["tr_idx"]], T1_GRID, T2_GRID)
        tr_preds.append(predict_ordinal_cutoffs(lgb_tr_p1[k], lgb_tr_p2[k], t1_k, t2_k))
        va_preds.append(predict_ordinal_cutoffs(p1_lgb[fm["va_idx"]], p2_lgb[fm["va_idx"]], t1_k, t2_k))
    res_lgb = evaluate_cv_predictions(y_3class, folds, lgb_tr_y, tr_preds, va_preds)
    print(f"  [v2_opt2_gte15b_lgb] TrF1={res_lgb['train_macro_f1']:.4f} VaF1={res_lgb['val_macro_f1']:.4f}±{res_lgb['val_macro_f1_std']:.4f} Med={res_lgb['medium_f1']:.4f} Gap={res_lgb['train_val_gap']:.4f} QWK={res_lgb['qwk']:.4f} Sev={res_lgb['severe_err_rate']*100:.2f}%", flush=True)

    # 4. Strict 2-Level Nested-CV Platt Simplex Ensemble (End-to-End Gap Verified)
    print("\n=== Step 4/4: Option 2 Nested-CV Platt Simplex Ensemble ===", flush=True)
    z_mlp = np.load(mlp_npz)
    win_svm_art = svm_arts[svm_win["exp_id"]]
    branches = {
        "svm": {"cumul": win_svm_art["cumul_oof"].astype(np.float64), "tr_p1": win_svm_art["tr_p1"], "tr_p2": win_svm_art["tr_p2"]},
        "mlp": {"cumul": z_mlp["cumul_oof"].astype(np.float64), "tr_p1": [z_mlp[f"tr_p1_f{k}"].astype(np.float64) for k in range(N_SPLITS)], "tr_p2": [z_mlp[f"tr_p2_f{k}"].astype(np.float64) for k in range(N_SPLITS)]},
        "lgb": {"cumul": np.column_stack([p1_lgb, p2_lgb]), "tr_p1": lgb_tr_p1, "tr_p2": lgb_tr_p2},
    }
    bkeys = ["svm", "mlp", "lgb"]

    p1_ens = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    p2_ens = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    fold_w1, fold_w2, fold_cutoffs = [], [], []
    ens_tr_y, ens_tr_preds, ens_va_preds = [], [], []

    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        inner_ids = [f for f in range(N_SPLITS) if f != k]
        folds_tr = folds[tr_idx]
        y_tr, y1_tr, y2_tr = y_3class[tr_idx], y1_all[tr_idx], y2_all[tr_idx]

        P1_in_l, P2_in_l, P1_va_l, P2_va_l, P1_tr_l, P2_tr_l = [], [], [], [], [], []
        for b in bkeys:
            pr1, pr2 = branches[b]["cumul"][:, 0], branches[b]["cumul"][:, 1]
            in1, in2 = np.empty(EXPECTED_TRAIN_ROWS), np.empty(EXPECTED_TRAIN_ROWS)
            for m in inner_ids:
                fm_mask, em_mask = (folds != k) & (folds != m), folds == m
                a1, b1 = fit_platt_1d(safe_logit(pr1[fm_mask]), y1_all[fm_mask])
                a2, b2 = fit_platt_1d(safe_logit(pr2[fm_mask]), y2_all[fm_mask])
                in1[em_mask], in2[em_mask] = enforce_ordinal_monotonicity(expit(a1 * safe_logit(pr1[em_mask]) + b1), expit(a2 * safe_logit(pr2[em_mask]) + b2))
            P1_in_l.append(in1[tr_idx])
            P2_in_l.append(in2[tr_idx])

            a1, b1 = fit_platt_1d(safe_logit(pr1[tr_idx]), y1_tr)
            a2, b2 = fit_platt_1d(safe_logit(pr2[tr_idx]), y2_tr)
            v1, v2 = enforce_ordinal_monotonicity(expit(a1 * safe_logit(pr1[va_idx]) + b1), expit(a2 * safe_logit(pr2[va_idx]) + b2))
            t1_p, t2_p = enforce_ordinal_monotonicity(expit(a1 * safe_logit(branches[b]["tr_p1"][k]) + b1), expit(a2 * safe_logit(branches[b]["tr_p2"][k]) + b2))
            P1_va_l.append(v1)
            P2_va_l.append(v2)
            P1_tr_l.append(t1_p)
            P2_tr_l.append(t2_p)

        P1_in, P2_in = np.column_stack(P1_in_l), np.column_stack(P2_in_l)
        P1_va, P2_va = np.column_stack(P1_va_l), np.column_stack(P2_va_l)
        P1_tr, P2_tr = np.column_stack(P1_tr_l), np.column_stack(P2_tr_l)

        p1_in_e, p2_in_e = np.empty(len(tr_idx)), np.empty(len(tr_idx))
        for m in inner_ids:
            fm_m, em_m = folds_tr != m, folds_tr == m
            w1_m, w2_m = fit_simplex_1d(P1_in[fm_m], y1_tr[fm_m]), fit_simplex_1d(P2_in[fm_m], y2_tr[fm_m])
            p1_in_e[em_m], p2_in_e[em_m] = enforce_ordinal_monotonicity(P1_in[em_m] @ w1_m, P2_in[em_m] @ w2_m)

        w1_k, w2_k = fit_simplex_1d(P1_in, y1_tr), fit_simplex_1d(P2_in, y2_tr)
        fold_w1.append(w1_k.tolist())
        fold_w2.append(w2_k.tolist())

        v1_e, v2_e = enforce_ordinal_monotonicity(P1_va @ w1_k, P2_va @ w2_k)
        t1_e, t2_e = enforce_ordinal_monotonicity(P1_tr @ w1_k, P2_tr @ w2_k)
        p1_ens[va_idx], p2_ens[va_idx] = v1_e, v2_e

        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_in_e, p2_in_e, y_tr, T1_GRID, T2_GRID)
        fold_cutoffs.append([float(t1_k), float(t2_k)])
        ens_tr_y.append(y_tr)
        ens_tr_preds.append(predict_ordinal_cutoffs(t1_e, t2_e, t1_k, t2_k))
        ens_va_preds.append(predict_ordinal_cutoffs(v1_e, v2_e, t1_k, t2_k))

    res_ens = evaluate_cv_predictions(y_3class, folds, ens_tr_y, ens_tr_preds, ens_va_preds)
    ll_m = 0.5 * (log_loss(y1_all, np.clip(p1_ens, 1e-7, 1.0 - 1e-7)) + log_loss(y2_all, np.clip(p2_ens, 1e-7, 1.0 - 1e-7)))
    br_m = 0.5 * (brier_score_loss(y1_all, p1_ens) + brier_score_loss(y2_all, p2_ens))
    mw1 = dict(zip(bkeys, [round(x, 4) for x in np.mean(fold_w1, axis=0)]))
    mw2 = dict(zip(bkeys, [round(x, 4) for x in np.mean(fold_w2, axis=0)]))
    med_c = [float(np.median([c[0] for c in fold_cutoffs])), float(np.median([c[1] for c in fold_cutoffs]))]

    print(
        f"[v2_opt2_gte15b_ens_simplex] End-to-End TrF1={res_ens['train_macro_f1']:.4f} | "
        f"VaF1={res_ens['val_macro_f1']:.4f}±{res_ens['val_macro_f1_std']:.4f} | "
        f"End-to-End Gap={res_ens['train_val_gap']:.4f} | MedF1={res_ens['medium_f1']:.4f} | "
        f"QWK={res_ens['qwk']:.4f} | Sev={res_ens['severe_err_rate']*100:.2f}% | "
        f"VaAcc={res_ens['val_accuracy']:.4f} | LL={ll_m:.5f} | Brier={br_m:.5f}"
    )
    print(f"  Mean w1={mw1} | Mean w2={mw2} | Median Cutoffs={med_c}")

    tracker_df = pd.read_csv(V2_TRACKER_CSV)
    drop_ids = {r["exp_id"] for r in svm_records} | {"v2_opt2_gte15b_lgb", "v2_opt2_gte15b_ens_simplex"}
    if tracker_df["exp_id"].isin(drop_ids).any():
        tracker_df[~tracker_df["exp_id"].isin(drop_ids)].to_csv(V2_TRACKER_CSV, index=False)

    for r in svm_records:
        eid = r["exp_id"]
        log_v2_experiment(
            exp_id=eid, branch="svm",
            change_summary=f"v2 Option 2 3-Class Pruned SVM (19.6k TF-IDF + 40 dom + 1.0*gte1.5B + 0.8*Qwen3 + 0.5*BGE, C={r['C']:.2f})",
            train_macro_f1=r["train_macro_f1"], val_macro_f1=r["val_macro_f1"], val_macro_f1_std=r["val_macro_f1_std"],
            medium_f1=r["medium_f1"], qwk=r["qwk"], severe_err_rate=r["severe_err_rate"],
            oof_probs=svm_arts[eid]["probs_3c"], decision="keep" if eid == svm_win["exp_id"] else "revert",
            expected_len=EXPECTED_TRAIN_ROWS, extra_oof_arrays={"cumul": svm_arts[eid]["cumul_oof"]},
        )
    log_v2_experiment(
        exp_id="v2_opt2_gte15b_lgb", branch="lgb",
        change_summary="v2 Option 2 3-Class Low-Var Extra-Trees LGB (PCA gte1.5B-160 + Qwen3-128 + BGE-64 + SVD64 + 40 dom)",
        train_macro_f1=res_lgb["train_macro_f1"], val_macro_f1=res_lgb["val_macro_f1"], val_macro_f1_std=res_lgb["val_macro_f1_std"],
        medium_f1=res_lgb["medium_f1"], qwk=res_lgb["qwk"], severe_err_rate=res_lgb["severe_err_rate"],
        oof_probs=combine_ordinal_probas(p1_lgb, p2_lgb).astype(np.float32), decision="keep",
        expected_len=EXPECTED_TRAIN_ROWS, extra_oof_arrays={"cumul": np.column_stack([p1_lgb, p2_lgb]).astype(np.float32)},
    )
    log_v2_experiment(
        exp_id="v2_opt2_gte15b_ens_simplex", branch="ensemble",
        change_summary=f"v2 Option 2 3-Class Low-Var Platt Simplex (gte1.5B+Qwen3+BGE SVM+MLP+LGB; w1={mw1}, w2={mw2}, cutoffs={med_c}, LL={ll_m:.4f})",
        train_macro_f1=res_ens["train_macro_f1"], val_macro_f1=res_ens["val_macro_f1"], val_macro_f1_std=res_ens["val_macro_f1_std"],
        medium_f1=res_ens["medium_f1"], qwk=res_ens["qwk"], severe_err_rate=res_ens["severe_err_rate"],
        oof_probs=combine_ordinal_probas(p1_ens, p2_ens).astype(np.float32), decision="keep",
        expected_len=EXPECTED_TRAIN_ROWS, extra_oof_arrays={"cumul": np.column_stack([p1_ens, p2_ens]).astype(np.float32)},
    )

    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"\nOption 2 complete in {time.perf_counter()-t_total:.1f}s (taco_test.csv untouched).")


if __name__ == "__main__":
    main()
