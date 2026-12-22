"""Stage 3 Final Test — One-Time Held-Out Evaluation on taco_test.csv (N=2,494).

Strictly executes the locked Stage 3 Multi-Encoder Low-Variance Simplex Ensemble
(v2_opt2_gte15b_ens_simplex: gte-Qwen2-1.5B + Qwen3-0.6B + bge-base + Pruned TF-IDF + 40 Domain) ONCE:
  1. Refits the 3 Stage 3 branches on 100% of the 23,189 training rows, fitting ALL
     TF-IDF vectorizers, PCA, SVD, scalers, and models strictly on train.
  2. Fits full-OOF Platt calibrators and non-negative Simplex weights strictly on
     the saved Stage 3 training OOF arrays (ZERO test exposure).
  3. Applies locked median CV cutoffs (t1=0.48, t2=0.50) + monotonicity (p2 <= p1)
     ONCE on taco_test.csv with ZERO tuning or cutoff adjustments.
"""

from __future__ import annotations

import hashlib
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, confusion_matrix, log_loss, precision_recall_fscore_support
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
LOCKED_T1 = 0.48
LOCKED_T2 = 0.50
EXPECTED_TEST_PID_SHA = "05ad50993d5266a66f3ed7fd6f89890968d22defd4482cccc01631320f9b79b4"


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_t)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi) if b == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(p[mask])))
    return float(ece)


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


def build_clean_tfidf_full() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("tfidf_title", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True), "title_clean_v2"),
            ("tfidf_desc", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True), "description_clean_v2"),
            ("tfidf_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_df=0.95, max_features=20000, sublinear_tf=True), "description_clean_v2"),
        ],
        remainder="drop",
    )


def build_pruned_tfidf() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("tfidf_title", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True), "title_clean_v2"),
            ("tfidf_desc", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True), "description_clean_v2"),
            ("tfidf_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_df=0.95, max_features=8000, sublinear_tf=True), "description_clean_v2"),
        ],
        remainder="drop",
    )


def compute_step5a_interactions_fixed(base_df: pd.DataFrame) -> pd.DataFrame:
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
    assert np.isfinite(out.to_numpy()).all()
    return out


def load_held_out_test() -> tuple[pd.DataFrame, np.ndarray]:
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
    assert test_df["title_raw"].isna().sum() == 0 and test_df["description_raw"].isna().sum() == 0
    test_df["problem_id"] = test_df["_dedup_key"].map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:12])
    test_df["title_clean_v2"] = test_df["title_raw"].map(clean_text_for_tfidf)
    test_df["description_clean_v2"] = test_df["description_raw"].map(clean_text_for_tfidf)

    pid_sha = hashlib.sha256("\n".join(test_df["problem_id"].astype(str)).encode("utf-8")).hexdigest()
    assert pid_sha == EXPECTED_TEST_PID_SHA, f"Test SHA mismatch: {pid_sha}"

    y_test = test_df["problem_class"].fillna("").astype(str).str.strip().str.lower().map(_RAW_TO_3CLASS).to_numpy(dtype=int)
    assert len(test_df) == 2494
    return test_df, y_test


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    # Check required test embedding files
    te_qwen_p = ARTIFACTS_DIR / "test_qwen3_emb_06b.npy"
    te_gte_p = ARTIFACTS_DIR / "test_gte_qwen2_15b.npy"
    te_bge_p = ARTIFACTS_DIR / "test_bge_head_tail.npy"
    for p in (te_qwen_p, te_gte_p, te_bge_p):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run notebooks/18_colab_extract_test_embeddings_both.ipynb on Colab T4 "
                "and place the downloaded files in task-prediction/artifacts/ first."
            )

    # Load train & test data + verify zero overlap & embedding integrity
    train_df, feat_cols_34 = load_v2_cached_features()
    assert len(train_df) == EXPECTED_TRAIN_ROWS and feat_cols_34 == V2_DOMAIN_FEATURES
    y_train = train_df["y_3class"].to_numpy(dtype=int)
    y1_tr, y2_tr = make_ordinal_targets(y_train)

    test_df, y_test = load_held_out_test()
    y1_te, y2_te = make_ordinal_targets(y_test)
    assert len(set(train_df["problem_id"].astype(str)).intersection(set(test_df["problem_id"].astype(str)))) == 0

    X_tr_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    X_tr_qwen = np.load(ARTIFACTS_DIR / "train_qwen3_emb_06b.npy").astype(np.float32)
    X_tr_gte = np.load(ARTIFACTS_DIR / "train_gte_qwen2_15b.npy").astype(np.float32)

    X_te_bge = np.load(te_bge_p).astype(np.float32)
    X_te_qwen = np.load(te_qwen_p).astype(np.float32)
    X_te_gte = np.load(te_gte_p).astype(np.float32)
    assert X_te_bge.shape == (2494, 768) and X_te_qwen.shape == (2494, 1024) and X_te_gte.shape == (2494, 1536)
    assert np.isfinite(X_te_bge).all() and np.isfinite(X_te_qwen).all() and np.isfinite(X_te_gte).all()

    print("=" * 94)
    print("STAGE 3 FINAL ONE-TIME HELD-OUT EVALUATION ON taco_test.csv (N=2,494)")
    print("=" * 94)
    print(f"Encoders: gte-Qwen2-1.5B (1536) + Qwen3-0.6B (1024) + BGE-base (768) | Locked cutoffs: ({LOCKED_T1}, {LOCKED_T2})")

    # 1. Fit full-OOF Platt calibrators & Simplex weights STRICTLY on saved Stage 3 training OOFs (zero test exposure)
    bkeys = ["svm", "mlp", "lgb"]
    oof_map = {
        "svm": np.load(V2_OOF_DIR / "v2_opt2_gte15b_svm_c006_cumul_oof.npy").astype(np.float64),
        "mlp": np.load(V2_OOF_DIR / "v2_opt2_gte15b_mlp_cumul_oof.npy").astype(np.float64),
        "lgb": np.load(V2_OOF_DIR / "v2_opt2_gte15b_lgb_cumul_oof.npy").astype(np.float64),
    }
    platt_params = {}
    P1_oof_cal, P2_oof_cal = [], []
    for b in bkeys:
        a1, b1 = fit_platt_1d(safe_logit(oof_map[b][:, 0]), y1_tr)
        a2, b2 = fit_platt_1d(safe_logit(oof_map[b][:, 1]), y2_tr)
        platt_params[b] = {"p1": (a1, b1), "p2": (a2, b2)}
        c1, c2 = enforce_ordinal_monotonicity(
            expit(a1 * safe_logit(oof_map[b][:, 0]) + b1),
            expit(a2 * safe_logit(oof_map[b][:, 1]) + b2),
        )
        P1_oof_cal.append(c1)
        P2_oof_cal.append(c2)

    w1_locked = fit_simplex_1d(np.column_stack(P1_oof_cal), y1_tr)
    w2_locked = fit_simplex_1d(np.column_stack(P2_oof_cal), y2_tr)
    print("Locked Full-OOF Simplex w1:", dict(zip(bkeys, [round(float(x), 4) for x in w1_locked])))
    print("Locked Full-OOF Simplex w2:", dict(zip(bkeys, [round(float(x), 4) for x in w2_locked])))

    # 2. Extract 40 domain features & fit all feature transformers STRICTLY on 100% train
    t_feat = time.perf_counter()
    dom_tr_40, _ = add_v2_step5_interactions(train_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_tr_40.columns)
    dom_te_40 = compute_step5a_interactions_fixed(extract_v2_domain_features(test_df))

    # Full TF-IDF for MLP SVD(64) + Pruned TF-IDF for SVM & LGB
    tf_full = build_clean_tfidf_full()
    X_tr_tf_full, X_te_tf_full = tf_full.fit_transform(train_df), tf_full.transform(test_df)
    svd_mlp = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
    X_tr_svd_mlp, X_te_svd_mlp = svd_mlp.fit_transform(X_tr_tf_full).astype(np.float32), svd_mlp.transform(X_te_tf_full).astype(np.float32)

    tf_pruned = build_pruned_tfidf()
    X_tr_tf_pr, X_te_tf_pr = tf_pruned.fit_transform(train_df), tf_pruned.transform(test_df)
    svd_lgb = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
    X_tr_svd_lgb, X_te_svd_lgb = svd_lgb.fit_transform(X_tr_tf_pr).astype(np.float32), svd_lgb.transform(X_te_tf_pr).astype(np.float32)

    # PCA fits strictly on 100% train
    pca_g = PCA(n_components=160, random_state=RANDOM_SEED)
    Xg_p_tr, Xg_p_te = pca_g.fit_transform(X_tr_gte).astype(np.float32), pca_g.transform(X_te_gte).astype(np.float32)
    pca_q = PCA(n_components=128, random_state=RANDOM_SEED)
    Xq_p_tr, Xq_p_te = pca_q.fit_transform(X_tr_qwen).astype(np.float32), pca_q.transform(X_te_qwen).astype(np.float32)
    pca_b = PCA(n_components=64, random_state=RANDOM_SEED)
    Xb_p_tr, Xb_p_te = pca_b.fit_transform(X_tr_bge).astype(np.float32), pca_b.transform(X_te_bge).astype(np.float32)

    # MLP scaled dense matrix (exact match to run_v2_opt2_gte15b_mlp.py)
    dom_tr_mlp, dom_te_mlp = dom_tr_40.copy(), dom_te_40.copy()
    for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
        dom_tr_mlp[c] = np.log1p(np.maximum(dom_tr_mlp[c].to_numpy(dtype=np.float64), 0.0))
        dom_te_mlp[c] = np.log1p(np.maximum(dom_te_mlp[c].to_numpy(dtype=np.float64), 0.0))
    imp_mlp = SimpleImputer(strategy="median")
    D_tr_m = imp_mlp.fit_transform(dom_tr_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
    D_te_m = imp_mlp.transform(dom_te_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
    sc_dom = StandardScaler()
    D_tr_m = (sc_dom.fit_transform(D_tr_m) * 0.6).astype(np.float32)
    D_te_m = (sc_dom.transform(D_te_m) * 0.6).astype(np.float32)

    def rms_scale(tr_b: np.ndarray, te_b: np.ndarray, mult: float) -> tuple[np.ndarray, np.ndarray]:
        rms = float(np.sqrt(np.mean(tr_b ** 2))) + 1e-6
        return (tr_b * (mult / rms)).astype(np.float32), (te_b * (mult / rms)).astype(np.float32)

    Xg_m_tr, Xg_m_te = rms_scale(Xg_p_tr, Xg_p_te, 1.0)
    Xq_m_tr, Xq_m_te = rms_scale(Xq_p_tr, Xq_p_te, 1.0)
    Xb_m_tr, Xb_m_te = rms_scale(Xb_p_tr, Xb_p_te, 0.7)
    Xs_m_tr, Xs_m_te = rms_scale(X_tr_svd_mlp, X_te_svd_mlp, 0.7)
    X_tr_mlp = np.hstack([Xg_m_tr, Xq_m_tr, Xb_m_tr, Xs_m_tr, D_tr_m]).astype(np.float32)
    X_te_mlp = np.hstack([Xg_m_te, Xq_m_te, Xb_m_te, Xs_m_te, D_te_m]).astype(np.float32)

    # SVM sparse matrix
    np40 = build_v2_numeric_linear_pipeline(cols_40)
    X_n_tr, X_n_te = np40.fit_transform(dom_tr_40), np40.transform(dom_te_40)
    ng, nq, nb = Normalizer("l2"), Normalizer("l2"), Normalizer("l2")
    Xg_s_tr, Xg_s_te = ng.fit_transform(X_tr_gte) * 1.0, ng.transform(X_te_gte) * 1.0
    Xq_s_tr, Xq_s_te = nq.fit_transform(X_tr_qwen) * 0.8, nq.transform(X_te_qwen) * 0.8
    Xb_s_tr, Xb_s_te = nb.fit_transform(X_tr_bge) * 0.5, nb.transform(X_te_bge) * 0.5
    X_tr_svm = sparse.hstack([X_tr_tf_pr, sparse.csr_matrix(X_n_tr), sparse.csr_matrix(Xg_s_tr), sparse.csr_matrix(Xq_s_tr), sparse.csr_matrix(Xb_s_tr)], format="csr")
    X_te_svm = sparse.hstack([X_te_tf_pr, sparse.csr_matrix(X_n_te), sparse.csr_matrix(Xg_s_te), sparse.csr_matrix(Xq_s_te), sparse.csr_matrix(Xb_s_te)], format="csr")

    # LGB dense matrix
    imp_lgb = SimpleImputer(strategy="median")
    D_tr_l = imp_lgb.fit_transform(dom_tr_40.to_numpy(dtype=np.float32)).astype(np.float32)
    D_te_l = imp_lgb.transform(dom_te_40.to_numpy(dtype=np.float32)).astype(np.float32)
    lgb_cols = [f"gte_pca_{i:03d}" for i in range(160)] + [f"qwen_pca_{i:03d}" for i in range(128)] + [f"bge_pca_{i:02d}" for i in range(64)] + cols_40 + [f"tfidf_svd_{i:02d}" for i in range(64)]
    X_tr_lgb_df = pd.DataFrame(np.hstack([Xg_p_tr, Xq_p_tr, Xb_p_tr, D_tr_l, X_tr_svd_lgb]).astype(np.float32), columns=lgb_cols)
    X_te_lgb_df = pd.DataFrame(np.hstack([Xg_p_te, Xq_p_te, Xb_p_te, D_te_l, X_te_svd_lgb]).astype(np.float32), columns=lgb_cols)
    print(f"Transformers fit strictly on 100% train in {time.perf_counter()-t_feat:.1f}s.", flush=True)

    # 3. Refit all 3 Stage 3 branches ONCE on 100% of the 23,189 training rows
    train_raw, test_raw = {}, {}

    # 3A. Isolated PyTorch Multi-Encoder MLP (3 seeds averaged, locked CV median epochs=21)
    t_b = time.perf_counter()
    worker = Path(__file__).resolve().parent / "_opt2_refit_mlp_worker.py"
    with tempfile.TemporaryDirectory() as tmpd:
        in_npz, out_npz = Path(tmpd) / "in.npz", Path(tmpd) / "out.npz"
        np.savez(in_npz, X_tr=X_tr_mlp, Y_tr=np.column_stack([y1_tr, y2_tr]).astype(np.float32), X_te=X_te_mlp)
        subprocess.run([sys.executable, str(worker), "--in-npz", str(in_npz), "--out-npz", str(out_npz), "--epochs", "21"], check=True)
        mout = np.load(out_npz)
        train_raw["mlp"] = enforce_ordinal_monotonicity(mout["tr_probs"][:, 0], mout["tr_probs"][:, 1])
        test_raw["mlp"] = enforce_ordinal_monotonicity(mout["te_probs"][:, 0], mout["te_probs"][:, 1])
    print(f"  [1/3] Refit Multi-Encoder MLP (3 seeds, 21 ep) in {time.perf_counter()-t_b:.1f}s", flush=True)

    # 3B. Multi-Encoder Extra-Trees LGB
    t_b = time.perf_counter()
    lgb_hp = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "extra_trees": True, "path_smooth": 20.0, "max_depth": 4, "num_leaves": 12,
        "min_child_samples": 120, "colsample_bytree": 0.15, "subsample": 0.8, "subsample_freq": 1,
        "reg_lambda": 35.0, "reg_alpha": 5.0, "min_split_gain": 0.05, "learning_rate": 0.03,
        "n_estimators": 1600, "random_state": RANDOM_SEED, "n_jobs": -1, "verbose": -1,
    }
    l1 = lgb.LGBMClassifier(**lgb_hp).fit(X_tr_lgb_df, y1_tr)
    l2 = lgb.LGBMClassifier(**lgb_hp).fit(X_tr_lgb_df, y2_tr)
    train_raw["lgb"] = enforce_ordinal_monotonicity(l1.predict_proba(X_tr_lgb_df)[:, 1], l2.predict_proba(X_tr_lgb_df)[:, 1])
    test_raw["lgb"] = enforce_ordinal_monotonicity(l1.predict_proba(X_te_lgb_df)[:, 1], l2.predict_proba(X_te_lgb_df)[:, 1])
    print(f"  [2/3] Refit Multi-Encoder Extra-Trees LGB in {time.perf_counter()-t_b:.1f}s", flush=True)

    # 3C. Multi-Encoder Pruned SVM (C=0.06, dual=False, CalibratedClassifierCV cv=3)
    t_b = time.perf_counter()
    s1 = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.06, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED), ensemble=True, n_jobs=1,
    ).fit(X_tr_svm, y1_tr)
    s2 = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.06, dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED),
        method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED), ensemble=True, n_jobs=1,
    ).fit(X_tr_svm, y2_tr)
    train_raw["svm"] = enforce_ordinal_monotonicity(s1.predict_proba(X_tr_svm)[:, 1], s2.predict_proba(X_tr_svm)[:, 1])
    test_raw["svm"] = enforce_ordinal_monotonicity(s1.predict_proba(X_te_svm)[:, 1], s2.predict_proba(X_te_svm)[:, 1])
    print(f"  [3/3] Refit Multi-Encoder Pruned SVM (C=0.06) in {time.perf_counter()-t_b:.1f}s", flush=True)

    # 4. Apply LOCKED Platt calibrators, Simplex weights, monotonicity, and locked cutoffs (0.48, 0.50)
    tr_p1_c, tr_p2_c, te_p1_c, te_p2_c = [], [], [], []
    for b in bkeys:
        a1, b1 = platt_params[b]["p1"]
        a2, b2 = platt_params[b]["p2"]
        c1_tr, c2_tr = enforce_ordinal_monotonicity(expit(a1 * safe_logit(train_raw[b][0]) + b1), expit(a2 * safe_logit(train_raw[b][1]) + b2))
        c1_te, c2_te = enforce_ordinal_monotonicity(expit(a1 * safe_logit(test_raw[b][0]) + b1), expit(a2 * safe_logit(test_raw[b][1]) + b2))
        tr_p1_c.append(c1_tr)
        tr_p2_c.append(c2_tr)
        te_p1_c.append(c1_te)
        te_p2_c.append(c2_te)

    p1_tr_e, p2_tr_e = enforce_ordinal_monotonicity(np.column_stack(tr_p1_c) @ w1_locked, np.column_stack(tr_p2_c) @ w2_locked)
    p1_te_e, p2_te_e = enforce_ordinal_monotonicity(np.column_stack(te_p1_c) @ w1_locked, np.column_stack(te_p2_c) @ w2_locked)

    y_pred_tr = predict_ordinal_cutoffs(p1_tr_e, p2_tr_e, LOCKED_T1, LOCKED_T2)
    y_pred_te = predict_ordinal_cutoffs(p1_te_e, p2_te_e, LOCKED_T1, LOCKED_T2)

    m_tr = compute_3class_metrics(y_train, y_pred_tr)
    m_te = compute_3class_metrics(y_test, y_pred_te)

    te_ll1 = float(log_loss(y1_te, np.clip(p1_te_e, 1e-7, 1.0 - 1e-7)))
    te_ll2 = float(log_loss(y2_te, np.clip(p2_te_e, 1e-7, 1.0 - 1e-7)))
    te_br1 = float(brier_score_loss(y1_te, p1_te_e))
    te_br2 = float(brier_score_loss(y2_te, p2_te_e))
    te_ece1 = compute_ece(y1_te, p1_te_e)
    te_ece2 = compute_ece(y2_te, p2_te_e)

    prec, rec, f1_c, supp = precision_recall_fscore_support(y_test, y_pred_te, labels=CLASS_LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_te, labels=CLASS_LABELS)

    # Pull Stage 3 CV reference from tracker
    tr_csv = pd.read_csv(V2_TRACKER_CSV)
    cv_row = tr_csv[tr_csv["exp_id"] == "v2_opt2_gte15b_ens_simplex"].iloc[-1]

    print("\n" + "=" * 94)
    print("STAGE 3 FINAL SUMMARY: TRAIN (100% REFIT) / 5-FOLD CV VAL / HELD-OUT TEST (taco_test.csv)")
    print("=" * 94)
    rows = [
        {"Split": "Train (100% Refit, N=23,189)", "Accuracy": m_tr["accuracy"], "Macro F1": m_tr["macro_f1"], "Medium F1": m_tr["medium_f1"], "QWK": m_tr["qwk"], "Severe Err %": m_tr["severe_err_rate"] * 100},
        {"Split": "5-Fold CV Val (Stage 3 Locked)", "Accuracy": 0.6902, "Macro F1": float(cv_row["val_macro_f1"]), "Medium F1": float(cv_row["medium_f1"]), "QWK": float(cv_row["qwk"]), "Severe Err %": float(cv_row["severe_err_rate"]) * 100},
        {"Split": "Held-Out Test (taco_test.csv, N=2,494)", "Accuracy": m_te["accuracy"], "Macro F1": m_te["macro_f1"], "Medium F1": m_te["medium_f1"], "QWK": m_te["qwk"], "Severe Err %": m_te["severe_err_rate"] * 100},
    ]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f"\nTest Calibration: LL=({te_ll1:.4f}, {te_ll2:.4f}) [mean {0.5*(te_ll1+te_ll2):.4f}] | "
        f"Brier=({te_br1:.4f}, {te_br2:.4f}) [mean {0.5*(te_br1+te_br2):.4f}] | "
        f"ECE=({te_ece1:.4f}, {te_ece2:.4f}) [mean {0.5*(te_ece1+te_ece2):.4f}]"
    )

    print("\n--- Per-Class Held-Out Test Performance ---")
    print(pd.DataFrame({"Class": CLASS_NAMES, "Support": [int(s) for s in supp], "Precision": prec, "Recall": rec, "F1": f1_c}).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- Held-Out Test Confusion Matrix ---")
    cm_df = pd.DataFrame(cm, index=[f"True {c}" for c in CLASS_NAMES], columns=[f"Pred {c}" for c in CLASS_NAMES])
    cm_df["Row Total"] = cm.sum(axis=1)
    print(cm_df.to_string())

    # Log to v2_experiment_tracker.csv & save JSON
    exp_id = "v2_opt2_final_test_simplex"
    if (tr_csv["exp_id"] == exp_id).any():
        tr_csv[tr_csv["exp_id"] != exp_id].to_csv(V2_TRACKER_CSV, index=False)

    te_cumul = np.column_stack([p1_te_e, p2_te_e]).astype(np.float32)
    te_probs3 = combine_ordinal_probas(p1_te_e, p2_te_e).astype(np.float32)
    log_v2_experiment(
        exp_id=exp_id,
        branch="ensemble",
        change_summary=(
            f"FINAL ONE-TIME HELD-OUT TEST (taco_test.csv, N=2494) of Stage 3 Multi-Encoder Simplex "
            f"(gte-Qwen2-1.5B + Qwen3-0.6B + BGE-base, locked cutoffs=({LOCKED_T1},{LOCKED_T2}); "
            f"Test Acc={m_te['accuracy']:.4f}, Test F1={m_te['macro_f1']:.4f}, Med F1={m_te['medium_f1']:.4f}, "
            f"QWK={m_te['qwk']:.4f}, Sev={m_te['severe_err_rate']*100:.2f}%, LL={0.5*(te_ll1+te_ll2):.4f})"
        ),
        train_macro_f1=m_tr["macro_f1"],
        val_macro_f1=m_te["macro_f1"],
        val_macro_f1_std=0.0,
        medium_f1=m_te["medium_f1"],
        qwk=m_te["qwk"],
        severe_err_rate=m_te["severe_err_rate"],
        oof_probs=te_probs3,
        decision="keep",
        expected_len=len(y_test),
        extra_oof_arrays={"cumul": te_cumul},
    )

    out_json = {
        "exp_id": exp_id,
        "locked_cutoffs": [LOCKED_T1, LOCKED_T2],
        "locked_simplex_w1": dict(zip(bkeys, [round(float(x), 6) for x in w1_locked])),
        "locked_simplex_w2": dict(zip(bkeys, [round(float(x), 6) for x in w2_locked])),
        "metrics_train_100pct_refit": m_tr,
        "metrics_cv_val_stage3": {
            "accuracy": 0.6902,
            "macro_f1": float(cv_row["val_macro_f1"]),
            "medium_f1": float(cv_row["medium_f1"]),
            "qwk": float(cv_row["qwk"]),
            "severe_err_rate": float(cv_row["severe_err_rate"]),
        },
        "metrics_held_out_test": {
            **m_te,
            "log_loss_p1": te_ll1,
            "log_loss_p2": te_ll2,
            "log_loss_mean": 0.5 * (te_ll1 + te_ll2),
            "brier_mean": 0.5 * (te_br1 + te_br2),
            "ece_mean": 0.5 * (te_ece1 + te_ece2),
        },
        "per_class_test": {CLASS_NAMES[i]: {"support": int(supp[i]), "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1_c[i])} for i in range(3)},
        "confusion_matrix_test": cm.tolist(),
    }
    (RESULTS_DIR / "v2_opt2_final_test_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"\nSaved results/v2_opt2_final_test_results.json | Total time: {time.perf_counter()-t_total:.1f}s")


if __name__ == "__main__":
    main()
