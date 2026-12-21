"""Meta-Ensemble: Strictly Nested-CV Calibration, Blending, Ordinal Cutoffs & Prior-Shift Stress Test.

Key guardrails implemented:
- Auto-discovers all full 5-fold OOF artifacts across Branches A, B, and C, plus any Fold-0 gate
  artifacts (e.g. existing ModernBERT Fold 0) for an honest Fold-0 blend preview.
- Strictly nested 5-fold CV for ALL post-training steps:
  1. Per-branch calibration (Platt for ordinal_2logit, Temperature for softmax_3logit, in-fold
     multinomial link for regression_1d) fit strictly on outer-train folds.
  2. Meta-blenders (3-class NLL Simplex, 2-threshold Ordinal Simplex, L2 Meta-LogReg stacker)
     fit strictly on outer-train folds.
  3. Ordinal thresholds — both expected-score (t1, t2) and 2-threshold (c1, c2) — tuned strictly
     on outer-train folds.
- Simulated Prior-Shift Stress Test (subsampling Easy in validation folds to 20/40/40 across
  5 folds x 5 draws) + Unsupervised EM Prior-Shift Calibration (Saerens et al., 2002).
- ZERO reads or touches of ``taco_test.csv``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
TASK_PREDICTION_ROOT = EXPERIMENT_ROOT.parent
if str(TASK_PREDICTION_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_PREDICTION_ROOT))

from experiment.shared.data import N_SPLITS, load_experiment_training_bundle  # noqa: E402
from experiment.shared.metrics_and_calibration import (  # noqa: E402
    apply_platt_ordinal_2logit,
    clip_probs,
    compute_metrics,
    compute_multiclass_calibration_metrics,
    fit_platt_ordinal_2logit,
    fit_temperature_3class,
    p_ge_to_probs_3,
    predict_expected_cutoffs,
    predict_ordinal_cutoffs,
    probs_3_to_expected_score,
    probs_3_to_p_ge,
    saerens_em_prior_shift,
    sample_prior_shifted_indices,
    tune_expected_cutoffs,
    tune_ordinal_cutoffs,
)
from experiment.shared.schema import BranchOOFArtifact, load_oof_artifact, save_oof_artifact  # noqa: E402

OUT_DIR = EXPERIMENT_ROOT / "meta_ensemble" / "outputs"

BRANCH_OUTPUT_DIRS = [
    EXPERIMENT_ROOT / "branch_a_transformer" / "outputs",
    EXPERIMENT_ROOT / "branch_b_embeddings" / "outputs",
    EXPERIMENT_ROOT / "branch_c_sparse_tabular" / "outputs",
]


def discover_oof_artifacts() -> tuple[list[BranchOOFArtifact], list[BranchOOFArtifact]]:
    """Return (full_5fold_artifacts, fold0_only_artifacts)."""
    full_list: list[BranchOOFArtifact] = []
    fold0_list: list[BranchOOFArtifact] = []
    for d in BRANCH_OUTPUT_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*_oof.npz")):
            art = load_oof_artifact(p)
            if bool(art.eval_mask.all()):
                full_list.append(art)
            elif bool((art.eval_mask == (art.fold_ids == 0)).all()):
                fold0_list.append(art)
    return full_list, fold0_list


def calibrate_branch_fold(
    art: BranchOOFArtifact,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit branch calibrator strictly on tr_mask and return (p3_tr, p3_va, pge_tr, pge_va, params)."""
    if art.head_type == "ordinal_2logit":
        params = fit_platt_ordinal_2logit(art.oof_logits[tr_mask], y[tr_mask])
        pge_tr, p3_tr = apply_platt_ordinal_2logit(art.oof_logits[tr_mask], params)
        pge_va, p3_va = apply_platt_ordinal_2logit(art.oof_logits[va_mask], params)
        return p3_tr, p3_va, pge_tr, pge_va, {"type": "platt_2logit", "params": [[round(x, 4) for x in p] for p in params]}
    if art.head_type == "softmax_3logit":
        temp = fit_temperature_3class(art.oof_logits[tr_mask], y[tr_mask])
        p3_tr = softmax(art.oof_logits[tr_mask].astype(np.float64) / temp, axis=1)
        p3_va = softmax(art.oof_logits[va_mask].astype(np.float64) / temp, axis=1)
        return p3_tr, p3_va, probs_3_to_p_ge(p3_tr), probs_3_to_p_ge(p3_va), {"type": "temp_3class", "T": round(temp, 4)}
    if art.head_type == "regression_1d":
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(art.oof_logits[tr_mask], y[tr_mask])
        p3_tr = lr.predict_proba(art.oof_logits[tr_mask])
        p3_va = lr.predict_proba(art.oof_logits[va_mask])
        return p3_tr, p3_va, probs_3_to_p_ge(p3_tr), probs_3_to_p_ge(p3_va), {"type": "logreg_1d_link"}
    raise ValueError(f"Unsupported head_type: {art.head_type}")


def fit_simplex_weights_3class(p3_list: list[np.ndarray], y: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Fit non-negative simplex weights minimizing 3-class NLL (strictly on training folds)."""
    m = len(p3_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    stack = np.stack([clip_probs(p, 1e-7) for p in p3_list], axis=0)  # (M, N, 3)
    idx_n = np.arange(len(y))
    uniform = np.full(m, 1.0 / m)

    def obj(w: np.ndarray) -> float:
        blend = np.tensordot(w, stack, axes=(0, 0))
        blend = clip_probs(blend, 1e-7)
        nll = -float(np.mean(np.log(blend[idx_n, y])))
        return nll + l2_reg * float(np.sum((w - uniform) ** 2))

    res = minimize(
        obj,
        x0=uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def fit_simplex_weights_binary(p_list: list[np.ndarray], y_bin: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Fit non-negative simplex weights minimizing binary NLL for one ordinal threshold."""
    m = len(p_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    stack = np.stack([clip_probs(p, 1e-7) for p in p_list], axis=0)  # (M, N)
    yb = y_bin.astype(np.float64)
    uniform = np.full(m, 1.0 / m)

    def obj(w: np.ndarray) -> float:
        b = clip_probs(np.tensordot(w, stack, axes=(0, 0)), 1e-7)
        nll = -float(np.mean(yb * np.log(b) + (1.0 - yb) * np.log(1.0 - b)))
        return nll + l2_reg * float(np.sum((w - uniform) ** 2))

    res = minimize(
        obj,
        x0=uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def run_nested_ensemble(
    artifacts: list[BranchOOFArtifact],
    y: np.ndarray,
    folds: np.ndarray,
    method: str,
) -> dict[str, Any]:
    """Run strictly nested 5-fold CV for a given meta-blending method over ``artifacts``."""
    n = len(y)
    m = len(artifacts)
    names = [a.model_id for a in artifacts]

    oof_p3 = np.zeros((n, 3), dtype=np.float64)
    oof_pge = np.zeros((n, 2), dtype=np.float64)
    pred_argmax = np.zeros(n, dtype=np.int32)
    pred_exp = np.zeros(n, dtype=np.int32)
    pred_ord = np.zeros(n, dtype=np.int32)

    fold_weights = []
    fold_exp_cutoffs = []
    fold_ord_cutoffs = []
    fold_cal_info = []

    for k in range(N_SPLITS):
        tr = folds != k
        va = folds == k

        p3_tr_list, p3_va_list = [], []
        pge_tr_list, pge_va_list = [], []
        cals_k = {}
        for a in artifacts:
            p3_tr, p3_va, pge_tr, pge_va, cinfo = calibrate_branch_fold(a, tr, va, y)
            p3_tr_list.append(p3_tr)
            p3_va_list.append(p3_va)
            pge_tr_list.append(pge_tr)
            pge_va_list.append(pge_va)
            cals_k[a.model_id] = cinfo
        fold_cal_info.append(cals_k)

        if method == "simplex_3class":
            w = fit_simplex_weights_3class(p3_tr_list, y[tr])
            tr_p3 = sum(w[i] * p3_tr_list[i] for i in range(m))
            va_p3 = sum(w[i] * p3_va_list[i] for i in range(m))
            tr_pge = probs_3_to_p_ge(tr_p3)
            va_pge = probs_3_to_p_ge(va_p3)
            fold_weights.append({names[i]: round(float(w[i]), 4) for i in range(m)})

        elif method == "simplex_ordinal":
            w1 = fit_simplex_weights_binary([p[:, 0] for p in pge_tr_list], (y[tr] >= 1).astype(np.int32))
            w2 = fit_simplex_weights_binary([p[:, 1] for p in pge_tr_list], (y[tr] >= 2).astype(np.int32))
            tr_p1 = sum(w1[i] * pge_tr_list[i][:, 0] for i in range(m))
            tr_p2 = np.minimum(tr_p1, sum(w2[i] * pge_tr_list[i][:, 1] for i in range(m)))
            va_p1 = sum(w1[i] * pge_va_list[i][:, 0] for i in range(m))
            va_p2 = np.minimum(va_p1, sum(w2[i] * pge_va_list[i][:, 1] for i in range(m)))
            tr_pge = np.column_stack([tr_p1, tr_p2])
            va_pge = np.column_stack([va_p1, va_p2])
            tr_p3 = p_ge_to_probs_3(tr_pge)
            va_p3 = p_ge_to_probs_3(va_pge)
            fold_weights.append(
                {
                    "w1": {names[i]: round(float(w1[i]), 4) for i in range(m)},
                    "w2": {names[i]: round(float(w2[i]), 4) for i in range(m)},
                }
            )

        elif method == "stack_logreg_l2":
            # Centered log-probabilities per calibrated branch
            def feat_mat(plist: list[np.ndarray]) -> np.ndarray:
                blocks = []
                for p in plist:
                    lp = np.log(clip_probs(p, 1e-6))
                    lp = lp - lp.mean(axis=1, keepdims=True)
                    blocks.append(lp)
                return np.hstack(blocks)

            X_m_tr = feat_mat(p3_tr_list)
            X_m_va = feat_mat(p3_va_list)
            meta_clf = LogisticRegression(C=0.15, max_iter=1000, solver="lbfgs")
            meta_clf.fit(X_m_tr, y[tr])
            tr_p3 = meta_clf.predict_proba(X_m_tr)
            va_p3 = meta_clf.predict_proba(X_m_va)
            tr_pge = probs_3_to_p_ge(tr_p3)
            va_pge = probs_3_to_p_ge(va_p3)
            fold_weights.append({"C": 0.15, "coef_l2_norm": round(float(np.linalg.norm(meta_clf.coef_)), 4)})

        else:
            raise ValueError(f"Unknown method: {method}")

        oof_p3[va] = va_p3
        oof_pge[va] = va_pge
        pred_argmax[va] = va_p3.argmax(axis=1)

        # Tune both ordinal cutoff rules STRICTLY on outer-train predictions
        t1, t2, _ = tune_expected_cutoffs(probs_3_to_expected_score(tr_p3), y[tr])
        c1, c2, _ = tune_ordinal_cutoffs(tr_pge, y[tr])
        fold_exp_cutoffs.append([round(t1, 4), round(t2, 4)])
        fold_ord_cutoffs.append([round(c1, 4), round(c2, 4)])
        pred_exp[va] = predict_expected_cutoffs(probs_3_to_expected_score(va_p3), t1, t2)
        pred_ord[va] = predict_ordinal_cutoffs(va_pge, c1, c2)

    fold_f1_exp = [float(f1_score(y[folds == k], pred_exp[folds == k], average="macro")) for k in range(N_SPLITS)]
    fold_f1_ord = [float(f1_score(y[folds == k], pred_ord[folds == k], average="macro")) for k in range(N_SPLITS)]

    mean_weights: Any = None
    if method == "simplex_3class":
        mean_weights = {nm: round(float(np.mean([fw[nm] for fw in fold_weights])), 4) for nm in names}
    elif method == "simplex_ordinal":
        mean_weights = {
            "w1": {nm: round(float(np.mean([fw["w1"][nm] for fw in fold_weights])), 4) for nm in names},
            "w2": {nm: round(float(np.mean([fw["w2"][nm] for fw in fold_weights])), 4) for nm in names},
        }

    return {
        "method": method,
        "models": names,
        "oof_p3": oof_p3,
        "oof_pge": oof_pge,
        "pred_exp": pred_exp,
        "pred_ord": pred_ord,
        "argmax": compute_metrics(y, pred_argmax),
        "expected_cutoffs": {
            **compute_metrics(y, pred_exp),
            "fold_f1_std": float(np.std(fold_f1_exp, ddof=0)),
            "per_fold_f1": [round(x, 5) for x in fold_f1_exp],
            "per_fold_cutoffs": fold_exp_cutoffs,
            "median_cutoffs": [
                round(float(np.median([c[0] for c in fold_exp_cutoffs])), 4),
                round(float(np.median([c[1] for c in fold_exp_cutoffs])), 4),
            ],
        },
        "ordinal_cutoffs": {
            **compute_metrics(y, pred_ord),
            "fold_f1_std": float(np.std(fold_f1_ord, ddof=0)),
            "per_fold_f1": [round(x, 5) for x in fold_f1_ord],
            "per_fold_cutoffs": fold_ord_cutoffs,
            "median_cutoffs": [
                round(float(np.median([c[0] for c in fold_ord_cutoffs])), 4),
                round(float(np.median([c[1] for c in fold_ord_cutoffs])), 4),
            ],
        },
        "calibration": compute_multiclass_calibration_metrics(oof_p3, y),
        "mean_weights": mean_weights,
        "fold_weights": fold_weights,
    }


def run_prior_shift_stress_test(
    oof_p3: np.ndarray,
    oof_pge: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    target_priors: tuple[float, float, float] = (0.20, 0.40, 0.40),
    n_draws_per_fold: int = 5,
) -> dict[str, Any]:
    """Simulated shifted-CV stress test (Easy subsampled to 20/40/40) + Saerens EM calibration.

    All base cutoffs (t1, t2) and (c1, c2) are fit strictly on the unshifted outer-train fold.
    Saerens EM runs purely UNSUPERVISED on the shifted validation probabilities + pi_train.
    """
    strategy_names = [
        "1_unadapted_argmax",
        "2_unadapted_ordinal_cutoffs",
        "3_unadapted_expected_cutoffs",
        "4_saerens_em_argmax",
        "5_saerens_em_ordinal_cutoffs",
        "6_saerens_em_expected_cutoffs",
    ]
    records: dict[str, list[dict[str, float]]] = {s: [] for s in strategy_names}
    em_prior_ests = []
    nll_before, nll_after = [], []
    ece_before, ece_after = [], []

    for k in range(N_SPLITS):
        tr = folds != k
        va = folds == k
        y_tr, y_va = y[tr], y[va]
        pi_train = np.bincount(y_tr, minlength=3).astype(np.float64) / len(y_tr)

        # Fit unshifted thresholds strictly on training fold
        t1_tr, t2_tr, _ = tune_expected_cutoffs(probs_3_to_expected_score(oof_p3[tr]), y_tr)
        c1_tr, c2_tr, _ = tune_ordinal_cutoffs(oof_pge[tr], y_tr)

        p3_va_all = oof_p3[va]
        pge_va_all = oof_pge[va]

        for r in range(n_draws_per_fold):
            sub = sample_prior_shifted_indices(y_va, target_priors=target_priors, seed=1000 + k * 100 + r)
            y_s = y_va[sub]
            p3_s = p3_va_all[sub]
            pge_s = pge_va_all[sub]

            # Unsupervised EM prior-shift adaptation (ZERO y_s labels used!)
            q_em, pi_est, _ = saerens_em_prior_shift(p3_s, pi_train)
            em_prior_ests.append(pi_est.tolist())

            cal_b = compute_multiclass_calibration_metrics(p3_s, y_s)
            cal_a = compute_multiclass_calibration_metrics(q_em, y_s)
            nll_before.append(cal_b["nll"])
            nll_after.append(cal_a["nll"])
            ece_before.append(cal_b["ece"])
            ece_after.append(cal_a["ece"])

            preds_map = {
                "1_unadapted_argmax": p3_s.argmax(axis=1),
                "2_unadapted_ordinal_cutoffs": predict_ordinal_cutoffs(pge_s, c1_tr, c2_tr),
                "3_unadapted_expected_cutoffs": predict_expected_cutoffs(probs_3_to_expected_score(p3_s), t1_tr, t2_tr),
                "4_saerens_em_argmax": q_em.argmax(axis=1),
                "5_saerens_em_ordinal_cutoffs": predict_ordinal_cutoffs(probs_3_to_p_ge(q_em), c1_tr, c2_tr),
                "6_saerens_em_expected_cutoffs": predict_expected_cutoffs(
                    probs_3_to_expected_score(q_em), t1_tr, t2_tr
                ),
            }
            for sname, yp in preds_map.items():
                m = compute_metrics(y_s, yp)
                records[sname].append(
                    {
                        "macro_f1": m["macro_f1"],
                        "medium_f1": m["medium_f1"],
                        "easy_f1": m["easy_f1"],
                        "hard_f1": m["hard_f1"],
                        "accuracy": m["accuracy"],
                        "qwk": m["qwk"],
                        "severe_err_rate": m["severe_err_rate"],
                    }
                )

    summary = {}
    for sname, rows in records.items():
        summary[sname] = {
            metric: round(float(np.mean([row[metric] for row in rows])), 5)
            for metric in rows[0]
        }
        summary[sname]["macro_f1_std"] = round(float(np.std([row["macro_f1"] for row in rows])), 5)

    em_arr = np.asarray(em_prior_ests)
    return {
        "simulated_target_priors": list(target_priors),
        "n_folds": N_SPLITS,
        "n_draws_per_fold": n_draws_per_fold,
        "total_eval_draws": N_SPLITS * n_draws_per_fold,
        "em_estimated_priors_mean": [round(float(x), 4) for x in em_arr.mean(axis=0)],
        "em_estimated_priors_std": [round(float(x), 4) for x in em_arr.std(axis=0)],
        "calibration_shift": {
            "unadapted_nll": round(float(np.mean(nll_before)), 5),
            "saerens_em_nll": round(float(np.mean(nll_after)), 5),
            "unadapted_ece": round(float(np.mean(ece_before)), 5),
            "saerens_em_ece": round(float(np.mean(ece_after)), 5),
        },
        "strategies": summary,
    }


def run_fold0_gate_preview(
    full_best_p3: np.ndarray,
    full_best_pge: np.ndarray,
    fold0_artifacts: list[BranchOOFArtifact],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Evaluate Fold-0-only Branch A checkpoints honestly via 2-way split inside Fold 0 (no leakage)."""
    out = {}
    va0 = folds == 0
    y0 = y[va0]
    base_p3_0 = full_best_p3[va0]
    base_pge_0 = full_best_pge[va0]
    base_m_arg = compute_metrics(y0, base_p3_0.argmax(axis=1))
    # Use outer-train folds 1..4 to pick base cutoffs for Fold 0 (strictly leak-free)
    t1_b, t2_b, _ = tune_expected_cutoffs(probs_3_to_expected_score(full_best_p3[~va0]), y[~va0])
    c1_b, c2_b, _ = tune_ordinal_cutoffs(full_best_pge[~va0], y[~va0])
    base_m_exp = compute_metrics(y0, predict_expected_cutoffs(probs_3_to_expected_score(base_p3_0), t1_b, t2_b))
    base_m_ord = compute_metrics(y0, predict_ordinal_cutoffs(base_pge_0, c1_b, c2_b))
    out["local_bc_ensemble_fold0"] = {
        "argmax_macro_f1": round(base_m_arg["macro_f1"], 5),
        "ordinal_cutoffs_macro_f1": round(base_m_ord["macro_f1"], 5),
        "ordinal_cutoffs_medium_f1": round(base_m_ord["medium_f1"], 5),
        "ordinal_cutoffs_qwk": round(base_m_ord["qwk"], 5),
        "expected_cutoffs_macro_f1": round(base_m_exp["macro_f1"], 5),
        "expected_cutoffs_medium_f1": round(base_m_exp["medium_f1"], 5),
        "expected_cutoffs_qwk": round(base_m_exp["qwk"], 5),
        "calibration": compute_multiclass_calibration_metrics(base_p3_0, y0),
    }

    for art in fold0_artifacts:
        p3_a = art.oof_probs_3class[va0].astype(np.float64)
        pge_a = art.oof_p_ge[va0].astype(np.float64)
        m_a_ord = compute_metrics(y0, predict_ordinal_cutoffs(pge_a, 0.50, 0.50))
        m_a_arg = compute_metrics(y0, p3_a.argmax(axis=1))
        rho = float(spearmanr(probs_3_to_expected_score(base_p3_0), probs_3_to_expected_score(p3_a)).statistic)

        # Inner 5-fold CV strictly inside Fold-0 validation set ONLY as a diagnostic preview of Branch A complementarity
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        blend_p3 = np.zeros_like(base_p3_0)
        blend_pred = np.zeros(len(y0), dtype=np.int32)
        ws = []
        for itr, iva in skf.split(np.zeros(len(y0)), y0):
            # Calibrate Branch A inside Fold-0 inner-train
            if art.head_type == "ordinal_2logit":
                p_par = fit_platt_ordinal_2logit(art.oof_logits[va0][itr], y0[itr])
                _, pa_tr = apply_platt_ordinal_2logit(art.oof_logits[va0][itr], p_par)
                _, pa_va = apply_platt_ordinal_2logit(art.oof_logits[va0][iva], p_par)
            else:
                pa_tr, pa_va = p3_a[itr], p3_a[iva]
            w = fit_simplex_weights_3class([base_p3_0[itr], pa_tr], y0[itr])
            ws.append(float(w[1]))
            b_tr = w[0] * base_p3_0[itr] + w[1] * pa_tr
            b_va = w[0] * base_p3_0[iva] + w[1] * pa_va
            blend_p3[iva] = b_va
            c1, c2, _ = tune_ordinal_cutoffs(probs_3_to_p_ge(b_tr), y0[itr])
            blend_pred[iva] = predict_ordinal_cutoffs(probs_3_to_p_ge(b_va), c1, c2)

        m_blend = compute_metrics(y0, blend_pred)
        out[art.model_id] = {
            "standalone_ord050_macro_f1": round(m_a_ord["macro_f1"], 5),
            "standalone_ord050_medium_f1": round(m_a_ord["medium_f1"], 5),
            "standalone_ord050_qwk": round(m_a_ord["qwk"], 5),
            "standalone_argmax_macro_f1": round(m_a_arg["macro_f1"], 5),
            "standalone_calibration": compute_multiclass_calibration_metrics(p3_a, y0),
            "spearman_corr_with_bc_ensemble": round(rho, 4),
            "fold0_diagnostic_blend_weight_branch_a": round(float(np.mean(ws)), 4),
            "fold0_diagnostic_blend_macro_f1": round(m_blend["macro_f1"], 5),
            "fold0_diagnostic_blend_medium_f1": round(m_blend["medium_f1"], 5),
            "fold0_diagnostic_blend_qwk": round(m_blend["qwk"], 5),
            "fold0_diagnostic_delta_vs_bc": round(m_blend["macro_f1"] - base_m_ord["macro_f1"], 5),
            "fold0_diagnostic_blend_nll": round(compute_multiclass_calibration_metrics(blend_p3, y0)["nll"], 5),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_experiment_training_bundle(include_interactions=True)
    y = bundle["y"]
    folds = bundle["folds"]
    df = bundle["df"]

    full_arts, fold0_arts = discover_oof_artifacts()
    assert len(full_arts) > 0, "No full 5-fold OOF artifacts found!"
    print(f"Discovered {len(full_arts)} full 5-fold OOF models + {len(fold0_arts)} Fold-0 gate models:", flush=True)
    for a in full_arts:
        print(f"  [5-Fold] {a.branch:8s} | {a.model_id:36s} | {a.head_type}", flush=True)
    for a in fold0_arts:
        print(f"  [Fold-0] {a.branch:8s} | {a.model_id:36s} | {a.head_type}", flush=True)

    # 1. Per-model individual nested-CV leaderboard (calibrated inside nested CV)
    individual_results = {}
    for a in full_arts:
        res_ind = run_nested_ensemble([a], y, folds, method="simplex_3class")
        individual_results[a.model_id] = {
            "branch": a.branch,
            "head_type": a.head_type,
            "train_macro_f1": round(float(a.train_macro_f1), 5),
            "argmax_macro_f1": round(res_ind["argmax"]["macro_f1"], 5),
            "expected_cutoffs": res_ind["expected_cutoffs"],
            "ordinal_cutoffs": res_ind["ordinal_cutoffs"],
            "calibration": res_ind["calibration"],
        }

    # 2. Pairwise Spearman correlation of expected scores across models
    scores_map = {a.model_id: probs_3_to_expected_score(a.oof_probs_3class) for a in full_arts}
    corr_matrix = {
        m1: {m2: round(float(spearmanr(scores_map[m1], scores_map[m2]).statistic), 4) for m2 in scores_map}
        for m1 in scores_map
    }

    # 3. Structured ablation groups (all strictly nested CV)
    by_id = {a.model_id: a for a in full_arts}
    ablation_groups: dict[str, list[BranchOOFArtifact]] = {
        "pure_sparse_only": [a for a in full_arts if "pure_sparse" in a.model_id],
        "branch_c_all": [a for a in full_arts if a.branch == "branch_c"],
        "branch_b_mlp_only": [a for a in full_arts if "mlp" in a.model_id],
        "branch_b_gbdt_only": [a for a in full_arts if "lgb" in a.model_id],
        "branch_b_all": [a for a in full_arts if a.branch == "branch_b"],
        "all_branches_no_gbdt": [a for a in full_arts if "lgb" not in a.model_id],
        "all_branches_no_pure_sparse": [a for a in full_arts if "pure_sparse" not in a.model_id],
        "all_available_branches": full_arts,
    }
    ablation_results = {}
    for gname, arts_g in ablation_groups.items():
        if not arts_g:
            continue
        res_g = run_nested_ensemble(arts_g, y, folds, method="simplex_3class")
        ablation_results[gname] = {
            "models": [a.model_id for a in arts_g],
            "expected_cutoffs_macro_f1": round(res_g["expected_cutoffs"]["macro_f1"], 5),
            "expected_cutoffs_medium_f1": round(res_g["expected_cutoffs"]["medium_f1"], 5),
            "expected_cutoffs_qwk": round(res_g["expected_cutoffs"]["qwk"], 5),
            "expected_cutoffs_severe_err": round(res_g["expected_cutoffs"]["severe_err_rate"], 5),
            "ordinal_cutoffs_macro_f1": round(res_g["ordinal_cutoffs"]["macro_f1"], 5),
            "ordinal_cutoffs_medium_f1": round(res_g["ordinal_cutoffs"]["medium_f1"], 5),
            "nll": round(res_g["calibration"]["nll"], 5),
            "brier": round(res_g["calibration"]["brier"], 5),
            "ece": round(res_g["calibration"]["ece"], 5),
            "mean_weights": res_g["mean_weights"],
        }

    # 4. Compare the 3 Meta-Blenders on ALL available full 5-fold models
    meta_comparisons = {}
    best_method = None
    best_f1 = -1.0
    best_res = None
    for method in ("simplex_3class", "simplex_ordinal", "stack_logreg_l2"):
        res_m = run_nested_ensemble(full_arts, y, folds, method=method)
        best_rule_f1 = max(res_m["expected_cutoffs"]["macro_f1"], res_m["ordinal_cutoffs"]["macro_f1"])
        meta_comparisons[method] = {k: v for k, v in res_m.items() if k not in ("oof_p3", "oof_pge", "pred_exp", "pred_ord")}
        if best_rule_f1 > best_f1:
            best_f1 = best_rule_f1
            best_method = method
            best_res = res_m

    assert best_res is not None and best_method is not None

    # 5. Simulated Prior-Shift Stress Test + Saerens EM on the best Meta-Ensemble
    shift_test = run_prior_shift_stress_test(
        oof_p3=best_res["oof_p3"],
        oof_pge=best_res["oof_pge"],
        y=y,
        folds=folds,
        target_priors=(0.20, 0.40, 0.40),
        n_draws_per_fold=5,
    )

    # 6. Fold-0 Gate Preview (existing ModernBERT + any Fold-0 Branch A contenders)
    fold0_preview = run_fold0_gate_preview(best_res["oof_p3"], best_res["oof_pge"], fold0_arts, y, folds)

    # 7. Error Analysis on best Meta-Ensemble predictions
    use_exp = best_res["expected_cutoffs"]["macro_f1"] >= best_res["ordinal_cutoffs"]["macro_f1"]
    best_pred = best_res["pred_exp"] if use_exp else best_res["pred_ord"]
    p3_best = best_res["oof_p3"]
    wrong_mask = best_pred != y
    conf_wrong = p3_best.max(axis=1)
    # Severe (+/-2) errors sorted by confidence
    sev_idx = np.where(np.abs(best_pred - y) == 2)[0]
    sev_order = sev_idx[np.argsort(-conf_wrong[sev_idx])[:15]]
    top_severe_errors = [
        {
            "row_idx": int(i),
            "title": str(df.iloc[i]["title_clean_v2"])[:80],
            "y_true": int(y[i]),
            "y_pred": int(best_pred[i]),
            "probs": [round(float(x), 3) for x in p3_best[i]],
            "desc_word_count": int(df.iloc[i]["desc_word_count"]),
            "max_constraint_log10": round(float(df.iloc[i]["max_constraint_log10"]), 2),
        }
        for i in sev_order
    ]

    # Save best meta-ensemble OOF artifact
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_oof_artifact(
        OUT_DIR / f"meta_best_{best_method}_oof.npz",
        BranchOOFArtifact(
            model_id=f"meta_best_{best_method}",
            branch="meta",
            head_type="softmax_3logit",
            oof_logits=np.log(clip_probs(best_res["oof_p3"], 1e-7)).astype(np.float32),
            oof_probs_3class=best_res["oof_p3"].astype(np.float32),
            oof_p_ge=best_res["oof_pge"].astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(len(y), dtype=bool),
            y_true=y,
            train_macro_f1=float("nan"),
            metadata={"best_method": best_method, "best_rule": "expected_cutoffs" if use_exp else "ordinal_cutoffs"},
        ),
    )

    full_report_json = {
        "has_full_5fold_branch_a": any(a.branch == "branch_a" for a in full_arts),
        "stage3_reference_cv_macro_f1": 0.693998,
        "best_meta_method": best_method,
        "best_decision_rule": "expected_cutoffs" if use_exp else "ordinal_cutoffs",
        "best_cv_macro_f1": round(best_f1, 5),
        "individual_models_nested_cv": individual_results,
        "ablation_groups_nested_cv": ablation_results,
        "meta_blenders_nested_cv": meta_comparisons,
        "spearman_corr_matrix": corr_matrix,
        "prior_shift_stress_test": shift_test,
        "fold0_branch_a_preview": fold0_preview,
        "error_analysis": {
            "total_errors": int(wrong_mask.sum()),
            "severe_errors_count": int(len(sev_idx)),
            "severe_errors_pct": round(float(len(sev_idx) / len(y) * 100.0), 3),
            "confusion_matrix": compute_metrics(y, best_pred)["confusion_matrix"],
            "top_15_confident_severe_errors": top_severe_errors,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "meta_ensemble_results.json").write_text(json.dumps(full_report_json, indent=2), encoding="utf-8")

    print(f"\n=== Meta-Ensemble Complete in {full_report_json['elapsed_sec']:.1f}s ===", flush=True)
    print(f"Best Meta-Blender: {best_method} ({full_report_json['best_decision_rule']}) -> Nested-CV Macro F1 = {best_f1:.5f}", flush=True)
    for mname, mres in meta_comparisons.items():
        ec = mres["expected_cutoffs"]
        oc = mres["ordinal_cutoffs"]
        cal = mres["calibration"]
        print(
            f"  {mname:18s} | ExpCut F1={ec['macro_f1']:.4f} (Med={ec['medium_f1']:.4f}, QWK={ec['qwk']:.4f}, Sev={ec['severe_err_rate']*100:.2f}%) | "
            f"OrdCut F1={oc['macro_f1']:.4f} (Med={oc['medium_f1']:.4f}) | NLL={cal['nll']:.4f} | ECE={cal['ece']:.4f}",
            flush=True,
        )
    print("\n--- Simulated Prior-Shift (20/40/40) Stress Test (Mean across 25 draws) ---", flush=True)
    print(f"  Saerens EM estimated priors: {shift_test['em_estimated_priors_mean']} (true: [0.20, 0.40, 0.40])", flush=True)
    print(f"  Calibration shift: NLL {shift_test['calibration_shift']['unadapted_nll']:.4f} -> {shift_test['calibration_shift']['saerens_em_nll']:.4f} | "
          f"ECE {shift_test['calibration_shift']['unadapted_ece']:.4f} -> {shift_test['calibration_shift']['saerens_em_ece']:.4f}", flush=True)
    for sname, svals in shift_test["strategies"].items():
        print(
            f"  {sname:36s} | Macro F1={svals['macro_f1']:.4f} | Med F1={svals['medium_f1']:.4f} | "
            f"Acc={svals['accuracy']:.4f} | QWK={svals['qwk']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
