"""Branch C — Pure Sparse + Domain Anchor (zero embeddings) AND Separate Hybrid SVM.

Key design & guardrails:
- Strictly reuses locked 5-fold CV (``artifacts/v2_cv_folds.npy``); zero touches of ``taco_test.csv``.
- Custom math/constraint-preserving TF-IDF token pattern so tokens like ``10^5``, ``10^9+7``,
  ``1e9``, ``998244353``, ``<=``, ``>=``, ``!=``, and ``mod`` are preserved rather than stripped.
- Pure Sparse models (``branch_c_pure_sparse_lr_ordinal``, ``branch_c_pure_sparse_lr_softmax``)
  contain ZERO dense embeddings to act as a clean, decorrelated lexical + constraint anchor.
- Hybrid LinearSVC (``branch_c_hybrid_svm_ordinal``) is trained and saved as a separate artifact.
- All vectorizers and scalers are fit strictly inside each fold's training split.
- Saves raw unclipped logits + fold IDs in standardized ``.npz`` format.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
TASK_PREDICTION_ROOT = EXPERIMENT_ROOT.parent
if str(TASK_PREDICTION_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_PREDICTION_ROOT))

from experiment.shared.data import (  # noqa: E402
    N_SPLITS,
    RANDOM_SEED,
    fit_transform_domain_fold,
    load_cached_embeddings,
    load_experiment_training_bundle,
)
from experiment.shared.metrics_and_calibration import (  # noqa: E402
    nested_cv_evaluate_probs,
    ordinal_logits_to_probs,
    predict_ordinal_cutoffs,
    softmax_logits_to_probs,
)
from experiment.shared.schema import BranchOOFArtifact, save_oof_artifact  # noqa: E402

OUT_DIR = EXPERIMENT_ROOT / "branch_c_sparse_tabular" / "outputs"

# Preserves 10^9+7, 10^5, 10^-6, 1e9, <=, >=, !=, ==, numbers, and words/identifiers.
MATH_TOKEN_PATTERN = (
    r"(?u)(?:10\^[+-]?\d+(?:\+\d+)?|\d+[eE][+-]?\d+|<=|>=|!=|==|[a-zA-Z0-9_]+(?:\^[a-zA-Z0-9_+-]+)?)"
)


def verify_math_tokenizer() -> list[str]:
    sample = "1 <= n <= 10^5, compute answer mod 10^9+7 or 998244353 with 1e9 precision >= 10^-6"
    toks = re.findall(MATH_TOKEN_PATTERN, sample.lower())
    for required in ("<=", "10^5", "mod", "10^9+7", "998244353", "1e9", ">=", "10^-6"):
        assert required in toks, f"Math tokenizer failed to preserve {required!r}: got {toks}"
    return toks


def build_fold_sparse_features(
    titles: np.ndarray,
    descs: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    X_dom_tr: np.ndarray,
    X_dom_va: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    vec_title = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=5000,
        sublinear_tf=True,
        token_pattern=MATH_TOKEN_PATTERN,
        dtype=np.float32,
    )
    vec_desc_word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=8,
        max_features=30000,
        sublinear_tf=True,
        token_pattern=MATH_TOKEN_PATTERN,
        dtype=np.float32,
    )
    vec_desc_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=15,
        max_features=25000,
        sublinear_tf=True,
        dtype=np.float32,
    )

    Xt_tr = vec_title.fit_transform(titles[tr_idx])
    Xt_va = vec_title.transform(titles[va_idx])

    Xw_tr = vec_desc_word.fit_transform(descs[tr_idx])
    Xw_va = vec_desc_word.transform(descs[va_idx])

    Xc_tr = vec_desc_char.fit_transform(descs[tr_idx])
    Xc_va = vec_desc_char.transform(descs[va_idx])

    # Scale domain block gently so 40 dense features stay balanced with L2-normalized TF-IDF blocks
    Xd_tr = sparse.csr_matrix(X_dom_tr * 0.15)
    Xd_va = sparse.csr_matrix(X_dom_va * 0.15)

    X_tr = sparse.hstack([Xt_tr, Xw_tr, Xc_tr, Xd_tr], format="csr", dtype=np.float32)
    X_va = sparse.hstack([Xt_va, Xw_va, Xc_va, Xd_va], format="csr", dtype=np.float32)
    return X_tr, X_va


def main() -> None:
    t0 = time.perf_counter()
    sample_toks = verify_math_tokenizer()
    print(f"Math tokenizer sanity check PASSED. Sample tokens: {sample_toks}", flush=True)

    bundle = load_experiment_training_bundle(include_interactions=True)
    df = bundle["df"]
    feat_df = bundle["feat_df"]
    feature_cols = bundle["feature_cols"]
    folds = bundle["folds"]
    y = bundle["y"]
    n = len(y)

    titles = df["title_clean_v2"].fillna("").astype(str).to_numpy()
    descs = df["description_clean_v2"].fillna("").astype(str).to_numpy()

    embs = load_cached_embeddings(
        names=("gte_qwen2_15b", "qwen3_06b", "bge_base"),
        expected_pid_sha256=bundle["problem_id_sha256"],
        l2_norm=True,
    )
    # Pre-scaled dense block strictly for the SEPARATE Hybrid SVM (never touched by Pure Sparse models)
    X_emb_hybrid = np.hstack(
        [
            embs["gte_qwen2_15b"] * 1.0,
            embs["qwen3_06b"] * 0.8,
            embs["bge_base"] * 0.5,
        ]
    ).astype(np.float32)

    oof_lr_ord_logits = np.zeros((n, 2), dtype=np.float32)
    oof_lr_sm_logits = np.zeros((n, 3), dtype=np.float32)
    oof_svm_hyb_logits = np.zeros((n, 2), dtype=np.float32)

    tr_f1_lr_ord, tr_f1_lr_sm, tr_f1_svm_hyb = [], [], []

    for k in range(N_SPLITS):
        tf = time.perf_counter()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        y_tr = y[tr_idx]

        X_dom_tr, X_dom_va, _ = fit_transform_domain_fold(feat_df, feature_cols, tr_idx, va_idx)
        X_sp_tr, X_sp_va = build_fold_sparse_features(titles, descs, tr_idx, va_idx, X_dom_tr, X_dom_va)

        # ------------------------------------------------------------------
        # 1. Pure Sparse + Domain Ordinal LogReg (C=0.35, L2) — ZERO embeddings
        # ------------------------------------------------------------------
        tr_z = np.zeros((len(tr_idx), 2), dtype=np.float32)
        va_z = np.zeros((len(va_idx), 2), dtype=np.float32)
        for j, thr in enumerate([1, 2]):
            clf = LogisticRegression(C=0.35, max_iter=1000, solver="lbfgs", random_state=RANDOM_SEED + k)
            clf.fit(X_sp_tr, (y_tr >= thr).astype(np.int32))
            tr_z[:, j] = clf.decision_function(X_sp_tr).astype(np.float32)
            va_z[:, j] = clf.decision_function(X_sp_va).astype(np.float32)
        oof_lr_ord_logits[va_idx] = va_z
        p_ge_tr, _, _ = ordinal_logits_to_probs(tr_z)
        tr_f1_lr_ord.append(float(f1_score(y_tr, predict_ordinal_cutoffs(p_ge_tr, 0.5, 0.5), average="macro")))

        # ------------------------------------------------------------------
        # 2. Pure Sparse + Domain 3-Class Softmax LogReg (C=0.35, L2) — ZERO embeddings
        # ------------------------------------------------------------------
        clf_sm = LogisticRegression(C=0.35, max_iter=1000, solver="lbfgs", random_state=RANDOM_SEED + k)
        clf_sm.fit(X_sp_tr, y_tr)
        oof_lr_sm_logits[va_idx] = clf_sm.decision_function(X_sp_va).astype(np.float32)
        tr_f1_lr_sm.append(float(f1_score(y_tr, clf_sm.predict(X_sp_tr), average="macro")))

        # ------------------------------------------------------------------
        # 3. Separate Hybrid Ordinal LinearSVC (Math TF-IDF + 40 Domain + Multi-Enc)
        #    Fit Platt scaling strictly inside fold to store calibrated-scale raw logits
        # ------------------------------------------------------------------
        X_hyb_tr = sparse.hstack([X_sp_tr, sparse.csr_matrix(X_emb_hybrid[tr_idx])], format="csr", dtype=np.float32)
        X_hyb_va = sparse.hstack([X_sp_va, sparse.csr_matrix(X_emb_hybrid[va_idx])], format="csr", dtype=np.float32)

        tr_svm_m = np.zeros((len(tr_idx), 2), dtype=np.float32)
        va_svm_m = np.zeros((len(va_idx), 2), dtype=np.float32)
        for j, thr in enumerate([1, 2]):
            svm = LinearSVC(C=0.06, dual=False, max_iter=2000, random_state=RANDOM_SEED + k)
            svm.fit(X_hyb_tr, (y_tr >= thr).astype(np.int32))
            # Raw margins are proportional to log-odds; meta-ensemble will Platt/temp-scale them in nested CV.
            # Multiply by ~2.0 (standard hinge-to-logit scale) only for default-threshold diagnostic; exact
            # calibration happens in nested CV from oof_logits.
            tr_svm_m[:, j] = svm.decision_function(X_hyb_tr).astype(np.float32)
            va_svm_m[:, j] = svm.decision_function(X_hyb_va).astype(np.float32)

        oof_svm_hyb_logits[va_idx] = va_svm_m
        p_ge_svm_tr, _, _ = ordinal_logits_to_probs(tr_svm_m * 2.0)
        tr_f1_svm_hyb.append(float(f1_score(y_tr, predict_ordinal_cutoffs(p_ge_svm_tr, 0.5, 0.5), average="macro")))

        print(f"[Branch C | Fold {k}] Done in {time.perf_counter()-tf:.1f}s (sparse_dim={X_sp_tr.shape[1]})", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_summary = {}

    # Save & evaluate Model 1: Pure Sparse Ordinal LogReg
    p_ge_1, p3_1, viol_1 = ordinal_logits_to_probs(oof_lr_ord_logits)
    ev_1 = nested_cv_evaluate_probs(p3_1, p_ge_1, y, folds)
    meta_1 = {
        "model_id": "branch_c_pure_sparse_lr_ordinal",
        "uses_embeddings": False,
        "tokenizer_preserves_math": True,
        "C": 0.35,
        "raw_mono_viol_pct": round(viol_1, 4),
        "train_macro_f1": round(float(np.mean(tr_f1_lr_ord)), 5),
        "nested_cv": ev_1,
    }
    save_oof_artifact(
        OUT_DIR / "branch_c_pure_sparse_lr_ordinal_oof.npz",
        BranchOOFArtifact(
            model_id="branch_c_pure_sparse_lr_ordinal",
            branch="branch_c",
            head_type="ordinal_2logit",
            oof_logits=oof_lr_ord_logits,
            oof_probs_3class=p3_1.astype(np.float32),
            oof_p_ge=p_ge_1.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1_lr_ord)),
            metadata=meta_1,
        ),
    )
    results_summary["branch_c_pure_sparse_lr_ordinal"] = meta_1

    # Save & evaluate Model 2: Pure Sparse 3-Class Softmax LogReg
    p_ge_2, p3_2 = softmax_logits_to_probs(oof_lr_sm_logits)
    ev_2 = nested_cv_evaluate_probs(p3_2, p_ge_2, y, folds)
    meta_2 = {
        "model_id": "branch_c_pure_sparse_lr_softmax",
        "uses_embeddings": False,
        "tokenizer_preserves_math": True,
        "C": 0.35,
        "train_macro_f1": round(float(np.mean(tr_f1_lr_sm)), 5),
        "nested_cv": ev_2,
    }
    save_oof_artifact(
        OUT_DIR / "branch_c_pure_sparse_lr_softmax_oof.npz",
        BranchOOFArtifact(
            model_id="branch_c_pure_sparse_lr_softmax",
            branch="branch_c",
            head_type="softmax_3logit",
            oof_logits=oof_lr_sm_logits,
            oof_probs_3class=p3_2.astype(np.float32),
            oof_p_ge=p_ge_2.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1_lr_sm)),
            metadata=meta_2,
        ),
    )
    results_summary["branch_c_pure_sparse_lr_softmax"] = meta_2

    # Save & evaluate Model 3: Separate Hybrid Ordinal LinearSVC (Platt-calibrated in nested CV for probs)
    from experiment.shared.metrics_and_calibration import apply_platt_ordinal_2logit, fit_platt_ordinal_2logit

    p_ge_3 = np.zeros((n, 2), dtype=np.float64)
    p3_3 = np.zeros((n, 3), dtype=np.float64)
    for k in range(N_SPLITS):
        tr = folds != k
        va = folds == k
        platt_params = fit_platt_ordinal_2logit(oof_svm_hyb_logits[tr], y[tr])
        p_ge_3[va], p3_3[va] = apply_platt_ordinal_2logit(oof_svm_hyb_logits[va], platt_params)

    ev_3 = nested_cv_evaluate_probs(p3_3, p_ge_3, y, folds)
    meta_3 = {
        "model_id": "branch_c_hybrid_svm_ordinal",
        "uses_embeddings": True,
        "separate_from_pure_sparse_anchor": True,
        "tokenizer_preserves_math": True,
        "C": 0.06,
        "train_macro_f1": round(float(np.mean(tr_f1_svm_hyb)), 5),
        "nested_cv": ev_3,
    }
    save_oof_artifact(
        OUT_DIR / "branch_c_hybrid_svm_ordinal_oof.npz",
        BranchOOFArtifact(
            model_id="branch_c_hybrid_svm_ordinal",
            branch="branch_c",
            head_type="ordinal_2logit",
            oof_logits=oof_svm_hyb_logits,
            oof_probs_3class=p3_3.astype(np.float32),
            oof_p_ge=p_ge_3.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1_svm_hyb)),
            metadata=meta_3,
        ),
    )
    results_summary["branch_c_hybrid_svm_ordinal"] = meta_3

    (OUT_DIR / "branch_c_summary.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\n=== Branch C Complete in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for mid, m in results_summary.items():
        ec = m["nested_cv"]["expected_cutoffs"]
        oc = m["nested_cv"]["ordinal_cutoffs"]
        cal = m["nested_cv"]["calibration"]
        print(
            f"  {mid:34s} | TrainF1={m['train_macro_f1']:.4f} | "
            f"Val(Ord)={oc['macro_f1']:.4f} (Med={oc['medium_f1']:.4f}, QWK={oc['qwk']:.4f}) | "
            f"Val(Exp)={ec['macro_f1']:.4f} (Med={ec['medium_f1']:.4f}) | NLL={cal['nll']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
