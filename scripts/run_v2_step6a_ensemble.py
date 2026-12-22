"""Step 6A — Leak-Free Nested-CV Calibration, Classical Ensembling & Cutoff Tuning.

Operates strictly on the 4 saved (23189, 2) OOF arrays in results/v2_oof/:
  - Step 3 LR  : v2_step3_lr_best_oof.npy   (v2_step3_lr_bge_c030)
  - Step 4 LGB : v2_step4_lgb_best_oof.npy  (v2_step4_lgb_pca128_svd64_base)
  - Step 5 SVM : v2_step5_svm_best_oof.npy  (v2_step5_svm_c020)
  - Step 5 MLP : v2_step5_mlp_best_oof.npy  (v2_step5_mlp_d04_wd1e2)

NEVER touches, loads, or evaluates on taco_test.csv.
Stops after saving the locked Step 6A ensemble config and OOF arrays.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
    EXPECTED_TRAIN_ROWS,
    N_SPLITS,
    RANDOM_SEED,
    V2_FOLDS_NPY,
    V2_OOF_DIR,
    V2_TRACKER_CSV,
    combine_ordinal_probas,
    compute_3class_metrics,
    enforce_ordinal_monotonicity,
    evaluate_cv_predictions,
    iter_v2_folds,
    load_v2_folds,
    log_v2_experiment,
    predict_ordinal_cutoffs,
    tune_ordinal_cutoffs_grid,
    verify_v2_folds,
)
from src.v2_features import load_v2_cached_features

EPS = 1e-6
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)
STACK_C_GRID = [0.01, 0.05, 0.10, 0.50, 1.0, 5.0]
ECE_N_BINS = 15

BRANCH_SPECS = [
    ("lr", "Step 3 LR", "v2_step3_lr_best_oof.npy", "v2_step3_lr_best_config.json"),
    ("lgb", "Step 4 LGB", "v2_step4_lgb_best_oof.npy", "v2_step4_lgb_best_config.json"),
    ("svm", "Step 5 SVM", "v2_step5_svm_best_oof.npy", "v2_step5_svm_best_config.json"),
    ("mlp", "Step 5 MLP", "v2_step5_mlp_best_oof.npy", "v2_step5_mlp_best_config.json"),
]

_LR_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = ECE_N_BINS) -> float:
    """Standard equal-width Expected Calibration Error on [0, 1]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(p[mask])))
    return float(ece)


def binary_cal_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "log_loss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "ece": compute_ece(y_true, p),
    }


def ordinal_cal_metrics(y1: np.ndarray, y2: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    m1 = binary_cal_metrics(y1, p1)
    m2 = binary_cal_metrics(y2, p2)
    return {
        "ll_p1": m1["log_loss"],
        "ll_p2": m2["log_loss"],
        "ll_mean": 0.5 * (m1["log_loss"] + m2["log_loss"]),
        "brier_p1": m1["brier"],
        "brier_p2": m2["brier"],
        "brier_mean": 0.5 * (m1["brier"] + m2["brier"]),
        "ece_p1": m1["ece"],
        "ece_p2": m2["ece"],
        "ece_mean": 0.5 * (m1["ece"] + m2["ece"]),
    }


# ---------------------------------------------------------------------------
# 1. Probability Calibrators (Platt Scaling on Logits & Temperature Scaling)
# ---------------------------------------------------------------------------
def fit_platt_1d(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling p = sigmoid(a * z + b) minimizing binary log-loss."""
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        s = a * z_arr + b
        # Stable softplus: log(1 + exp(s)) - y*s
        loss = np.mean(np.logaddexp(0.0, s) - y_arr * s)
        p = expit(s)
        diff = (p - y_arr) / len(y_arr)
        ga = float(np.dot(diff, z_arr))
        gb = float(np.sum(diff))
        return float(loss), np.array([ga, gb], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.05, 20.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])


def apply_platt_1d(z: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    a, b = params
    return expit(a * np.asarray(z, dtype=np.float64) + b)


def fit_temp_1d(z: np.ndarray, y: np.ndarray) -> float:
    """Fit 1-parameter temperature scaling p = sigmoid(z / T) minimizing binary log-loss."""
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    def obj(t_val: float) -> float:
        s = z_arr / t_val
        return float(np.mean(np.logaddexp(0.0, s) - y_arr * s))

    res = minimize_scalar(obj, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_temp_1d(z: np.ndarray, temp: float) -> np.ndarray:
    return expit(np.asarray(z, dtype=np.float64) / float(temp))


def fit_branch_calibrator(
    p1_tr: np.ndarray,
    p2_tr: np.ndarray,
    y1_tr: np.ndarray,
    y2_tr: np.ndarray,
    method: str,
) -> dict[str, Any]:
    if method == "raw":
        return {"method": "raw"}
    z1 = safe_logit(p1_tr)
    z2 = safe_logit(p2_tr)
    if method == "platt":
        a1, b1 = fit_platt_1d(z1, y1_tr)
        a2, b2 = fit_platt_1d(z2, y2_tr)
        return {"method": "platt", "p1": {"a": a1, "b": b1}, "p2": {"a": a2, "b": b2}}
    if method == "temp":
        t1 = fit_temp_1d(z1, y1_tr)
        t2 = fit_temp_1d(z2, y2_tr)
        return {"method": "temp", "p1": {"T": t1}, "p2": {"T": t2}}
    raise ValueError(f"Unknown calibration method: {method}")


def apply_branch_calibrator(
    p1: np.ndarray,
    p2: np.ndarray,
    cal: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    m = cal["method"]
    if m == "raw":
        return np.clip(p1, EPS, 1.0 - EPS), np.clip(p2, EPS, 1.0 - EPS)
    z1 = safe_logit(p1)
    z2 = safe_logit(p2)
    if m == "platt":
        c1 = apply_platt_1d(z1, (cal["p1"]["a"], cal["p1"]["b"]))
        c2 = apply_platt_1d(z2, (cal["p2"]["a"], cal["p2"]["b"]))
        return c1, c2
    if m == "temp":
        c1 = apply_temp_1d(z1, cal["p1"]["T"])
        c2 = apply_temp_1d(z2, cal["p2"]["T"])
        return c1, c2
    raise ValueError(f"Unknown calibration method: {m}")


# ---------------------------------------------------------------------------
# 2. Ensembling Methods (Simplex Blend & L2 LR Stacking on Calibrated Logits)
# ---------------------------------------------------------------------------
def fit_simplex_weights_1d(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Find w >= 0, sum(w) = 1 minimizing binary log-loss of P @ w (strictly convex)."""
    P_arr = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0 - EPS)
    y_arr = np.asarray(y, dtype=np.float64)
    n_models = P_arr.shape[1]

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(P_arr @ w, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p))
        dloss_dp = -(y_arr / p - (1.0 - y_arr) / (1.0 - p)) / len(y_arr)
        grad = P_arr.T @ dloss_dp
        return float(loss), grad

    w0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        x0=w0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n_models)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)
    return w


def fit_simplex_weights_shared(P1: np.ndarray, P2: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """Find single shared w >= 0, sum(w) = 1 minimizing mean binary log-loss across p1 and p2."""
    P1_arr = np.clip(np.asarray(P1, dtype=np.float64), EPS, 1.0 - EPS)
    P2_arr = np.clip(np.asarray(P2, dtype=np.float64), EPS, 1.0 - EPS)
    y1_arr = np.asarray(y1, dtype=np.float64)
    y2_arr = np.asarray(y2, dtype=np.float64)
    n_models = P1_arr.shape[1]

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p1 = np.clip(P1_arr @ w, 1e-12, 1.0 - 1e-12)
        p2 = np.clip(P2_arr @ w, 1e-12, 1.0 - 1e-12)
        l1 = -np.mean(y1_arr * np.log(p1) + (1.0 - y1_arr) * np.log(1.0 - p1))
        l2 = -np.mean(y2_arr * np.log(p2) + (1.0 - y2_arr) * np.log(1.0 - p2))
        g1 = P1_arr.T @ (-(y1_arr / p1 - (1.0 - y1_arr) / (1.0 - p1)) / len(y1_arr))
        g2 = P2_arr.T @ (-(y2_arr / p2 - (1.0 - y2_arr) / (1.0 - p2)) / len(y2_arr))
        return float(0.5 * (l1 + l2)), 0.5 * (g1 + g2)

    w0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        x0=w0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n_models)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def make_l2_lr(c_val: float) -> LogisticRegression:
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
    return LogisticRegression(
        C=float(c_val),
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_SEED,
    )


def evaluate_oof_with_nested_cutoffs(
    p1_oof: np.ndarray,
    p2_oof: np.ndarray,
    y_3class: np.ndarray,
    folds: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate a (23189, 2) OOF array using strictly nested-CV ordinal cutoffs (fit on folds != k)."""
    p1_m, p2_m = enforce_ordinal_monotonicity(p1_oof, p2_oof)
    val_preds = []
    tr_true = []
    tr_preds = []
    cutoffs = []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
            p1_m[tr_idx], p2_m[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID
        )
        cutoffs.append([float(t1_k), float(t2_k)])
        tr_true.append(y_3class[tr_idx])
        tr_preds.append(predict_ordinal_cutoffs(p1_m[tr_idx], p2_m[tr_idx], t1_k, t2_k))
        val_preds.append(predict_ordinal_cutoffs(p1_m[va_idx], p2_m[va_idx], t1_k, t2_k))

    res = evaluate_cv_predictions(y_3class, folds, tr_true, tr_preds, val_preds)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    cal_m = ordinal_cal_metrics(y1_all, y2_all, p1_m, p2_m)
    return {
        "val_accuracy": res["val_accuracy"],
        "val_macro_f1": res["val_macro_f1"],
        "val_macro_f1_std": res["val_macro_f1_std"],
        "medium_f1": res["medium_f1"],
        "qwk": res["qwk"],
        "severe_err_rate": res["severe_err_rate"],
        "cutoffs": cutoffs,
        "cal_metrics": cal_m,
    }


def main() -> None:
    t0 = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    # Load targets & locked 5-fold splits (ZERO test-set reads)
    cached_df, _ = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    # Load 4 saved (23189, 2) OOF arrays
    raw_oofs: dict[str, np.ndarray] = {}
    branch_cfgs: dict[str, dict] = {}
    for key, label, oof_file, cfg_file in BRANCH_SPECS:
        arr = np.load(V2_OOF_DIR / oof_file).astype(np.float64)
        assert arr.shape == (EXPECTED_TRAIN_ROWS, 2), f"{oof_file}: unexpected shape {arr.shape}"
        assert np.isfinite(arr).all(), f"{oof_file}: non-finite values"
        raw_oofs[key] = arr
        branch_cfgs[key] = json.loads((V2_OOF_DIR / cfg_file).read_text(encoding="utf-8"))

    branch_keys = [b[0] for b in BRANCH_SPECS]
    branch_labels = {b[0]: b[1] for b in BRANCH_SPECS}

    # =========================================================================
    # PART 1: Per-Branch Nested-CV Calibration (Raw vs Platt vs Temperature)
    # =========================================================================
    print("=" * 92)
    print("PART 1: PER-BRANCH CALIBRATION STRICTLY INSIDE NESTED 5-FOLD CV")
    print("=" * 92)

    cal_audit: dict[str, dict[str, Any]] = {}
    best_cal_method: dict[str, str] = {}
    cal_oof_selected: dict[str, np.ndarray] = {}

    cal_rows_table = []
    for key in branch_keys:
        p1_raw = raw_oofs[key][:, 0]
        p2_raw = raw_oofs[key][:, 1]
        method_oofs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        method_metrics: dict[str, dict[str, float]] = {}

        for method in ("raw", "platt", "temp"):
            p1_c = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
            p2_c = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
            for k, (tr_idx, va_idx) in enumerate(outer_splits):
                cal_obj = fit_branch_calibrator(
                    p1_raw[tr_idx], p2_raw[tr_idx], y1_all[tr_idx], y2_all[tr_idx], method=method
                )
                c1_va, c2_va = apply_branch_calibrator(p1_raw[va_idx], p2_raw[va_idx], cal_obj)
                c1_va, c2_va = enforce_ordinal_monotonicity(c1_va, c2_va)
                p1_c[va_idx] = c1_va
                p2_c[va_idx] = c2_va

            m = ordinal_cal_metrics(y1_all, y2_all, p1_c, p2_c)
            method_oofs[method] = (p1_c, p2_c)
            method_metrics[method] = m
            cal_rows_table.append(
                {
                    "Branch": branch_labels[key],
                    "Method": method,
                    "LL_p1": m["ll_p1"],
                    "LL_p2": m["ll_p2"],
                    "LL_mean": m["ll_mean"],
                    "Brier_p1": m["brier_p1"],
                    "Brier_p2": m["brier_p2"],
                    "Brier_mean": m["brier_mean"],
                    "ECE_p1": m["ece_p1"],
                    "ECE_p2": m["ece_p2"],
                    "ECE_mean": m["ece_mean"],
                }
            )

        # Select best calibration method per branch by lowest nested-CV mean Log-loss
        # (tie-break by mean Brier, then mean ECE)
        chosen = min(
            ("raw", "platt", "temp"),
            key=lambda m_name: (
                method_metrics[m_name]["ll_mean"],
                method_metrics[m_name]["brier_mean"],
                method_metrics[m_name]["ece_mean"],
            ),
        )
        best_cal_method[key] = chosen
        p1_best, p2_best = method_oofs[chosen]
        cal_oof_selected[key] = np.column_stack([p1_best, p2_best])

        # Also fit full-OOF calibrator parameters for locked Step 6B deployment
        full_cal_params = fit_branch_calibrator(p1_raw, p2_raw, y1_all, y2_all, method=chosen)
        cal_audit[key] = {
            "label": branch_labels[key],
            "exp_id": branch_cfgs[key]["exp_id"],
            "selected_method": chosen,
            "full_oof_calibrator_params": full_cal_params,
            "metrics_by_method": method_metrics,
        }

    cal_df = pd.DataFrame(cal_rows_table)
    print(cal_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSelected calibration method per branch (strictly by nested-CV Log-loss):")
    for key in branch_keys:
        ch = best_cal_method[key]
        raw_m = cal_audit[key]["metrics_by_method"]["raw"]
        ch_m = cal_audit[key]["metrics_by_method"][ch]
        print(
            f"  {branch_labels[key]:12s} -> {ch:5s} | "
            f"LL: {raw_m['ll_mean']:.5f} -> {ch_m['ll_mean']:.5f} ({ch_m['ll_mean'] - raw_m['ll_mean']:+.5f}) | "
            f"Brier: {raw_m['brier_mean']:.5f} -> {ch_m['brier_mean']:.5f} ({ch_m['brier_mean'] - raw_m['brier_mean']:+.5f}) | "
            f"ECE: {raw_m['ece_mean']:.5f} -> {ch_m['ece_mean']:.5f} ({ch_m['ece_mean'] - raw_m['ece_mean']:+.5f})"
        )

    # =========================================================================
    # PART 2: Leak-Free 2-Level Nested CV for Classical Ensembling & Cutoffs
    # =========================================================================
    # Inside each outer fold k:
    #   - Outer training set is folds != k (4 folds).
    #   - Outer validation set is fold k (never touched by calibrator, ensemble, or cutoffs).
    #   - To avoid ANY in-sample optimism on folds != k when fitting the ensemble and tuning (t1, t2):
    #     1. Build inner-OOF calibrated branch probs on folds != k (for each m != k, fit branch
    #        calibrator on folds != {k, m}, apply to fold m).
    #     2. Fit branch calibrators on all folds != k and apply to fold k.
    #     3. Fit ensemble (simplex / LR stack) on inner-OOF calibrated probs of folds != k,
    #        and also build inner-OOF ensemble predictions on folds != k (for each m != k, fit
    #        ensemble on folds != {k, m} and predict fold m) so (t1_k, t2_k) are tuned strictly
    #        on out-of-fold ensemble predictions!
    print("\n" + "=" * 92)
    print("PART 2: STRICT 2-LEVEL NESTED-CV ENSEMBLING (SIMPLEX BLEND vs L2 LR STACKING)")
    print("=" * 92)

    def get_inner_and_outer_calibrated(outer_k: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return strictly leak-free calibrated [p1, p2] on tr_idx (inner-OOF) and va_idx (outer)."""
        tr_mask = folds != outer_k
        va_mask = folds == outer_k
        inner_fold_ids = [f for f in range(N_SPLITS) if f != outer_k]

        inner_cal: dict[str, np.ndarray] = {}
        outer_cal: dict[str, np.ndarray] = {}
        for key in branch_keys:
            method = best_cal_method[key]
            p1_r = raw_oofs[key][:, 0]
            p2_r = raw_oofs[key][:, 1]

            # Inner 4-fold OOF calibration on folds != outer_k
            p1_in = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
            p2_in = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
            for m in inner_fold_ids:
                fit_m = (folds != outer_k) & (folds != m)
                eval_m = folds == m
                cal_m = fit_branch_calibrator(p1_r[fit_m], p2_r[fit_m], y1_all[fit_m], y2_all[fit_m], method)
                c1, c2 = apply_branch_calibrator(p1_r[eval_m], p2_r[eval_m], cal_m)
                c1, c2 = enforce_ordinal_monotonicity(c1, c2)
                p1_in[eval_m] = c1
                p2_in[eval_m] = c2
            inner_cal[key] = np.column_stack([p1_in[tr_mask], p2_in[tr_mask]])

            # Outer fold k calibration fit strictly on folds != outer_k
            cal_o = fit_branch_calibrator(p1_r[tr_mask], p2_r[tr_mask], y1_all[tr_mask], y2_all[tr_mask], method)
            c1_o, c2_o = apply_branch_calibrator(p1_r[va_mask], p2_r[va_mask], cal_o)
            c1_o, c2_o = enforce_ordinal_monotonicity(c1_o, c2_o)
            outer_cal[key] = np.column_stack([c1_o, c2_o])

        return inner_cal, outer_cal

    # Precompute inner/outer calibrated matrices for all 5 outer folds
    nested_cal_cache = []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        in_cal, out_cal = get_inner_and_outer_calibrated(k)
        P1_tr = np.column_stack([in_cal[b][:, 0] for b in branch_keys])
        P2_tr = np.column_stack([in_cal[b][:, 1] for b in branch_keys])
        P1_va = np.column_stack([out_cal[b][:, 0] for b in branch_keys])
        P2_va = np.column_stack([out_cal[b][:, 1] for b in branch_keys])
        nested_cal_cache.append(
            {
                "fold": k,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "folds_tr": folds[tr_idx],
                "y_tr": y_3class[tr_idx],
                "y1_tr": y1_all[tr_idx],
                "y2_tr": y2_all[tr_idx],
                "P1_tr": P1_tr,
                "P2_tr": P2_tr,
                "P1_va": P1_va,
                "P2_va": P2_va,
                "Z1_tr": safe_logit(P1_tr),
                "Z2_tr": safe_logit(P2_tr),
                "Z1_va": safe_logit(P1_va),
                "Z2_va": safe_logit(P2_va),
                "Zboth_tr": np.hstack([safe_logit(P1_tr), safe_logit(P2_tr)]),
                "Zboth_va": np.hstack([safe_logit(P1_va), safe_logit(P2_va)]),
            }
        )

    # -------------------------------------------------------------------------
    # Method A: Constrained Simplex Blend (evaluate both per-threshold & shared)
    # -------------------------------------------------------------------------
    def run_simplex_nested(per_threshold: bool = True) -> dict[str, Any]:
        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        fold_w1, fold_w2 = [], []
        fold_tr_true, fold_tr_preds, fold_va_preds, fold_cutoffs = [], [], [], []
        raw_mono_viols = 0

        for k, fc in enumerate(nested_cal_cache):
            tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
            P1_tr, P2_tr = fc["P1_tr"], fc["P2_tr"]
            P1_va, P2_va = fc["P1_va"], fc["P2_va"]
            y1_tr, y2_tr, y_tr = fc["y1_tr"], fc["y2_tr"], fc["y_tr"]
            folds_tr = fc["folds_tr"]
            inner_ids = [f for f in range(N_SPLITS) if f != k]

            # Inner-OOF simplex predictions on tr_idx for leak-free (t1, t2) cutoff tuning
            p1_in_oof = np.empty(len(tr_idx), dtype=np.float64)
            p2_in_oof = np.empty(len(tr_idx), dtype=np.float64)
            for m in inner_ids:
                fit_m = folds_tr != m
                ev_m = folds_tr == m
                if per_threshold:
                    w1_m = fit_simplex_weights_1d(P1_tr[fit_m], y1_tr[fit_m])
                    w2_m = fit_simplex_weights_1d(P2_tr[fit_m], y2_tr[fit_m])
                else:
                    w_m = fit_simplex_weights_shared(P1_tr[fit_m], P2_tr[fit_m], y1_tr[fit_m], y2_tr[fit_m])
                    w1_m, w2_m = w_m, w_m
                b1_m, b2_m = enforce_ordinal_monotonicity(P1_tr[ev_m] @ w1_m, P2_tr[ev_m] @ w2_m)
                p1_in_oof[ev_m] = b1_m
                p2_in_oof[ev_m] = b2_m

            # Fit outer fold k simplex weights on all tr_idx
            if per_threshold:
                w1_k = fit_simplex_weights_1d(P1_tr, y1_tr)
                w2_k = fit_simplex_weights_1d(P2_tr, y2_tr)
            else:
                w_k = fit_simplex_weights_shared(P1_tr, P2_tr, y1_tr, y2_tr)
                w1_k, w2_k = w_k, w_k

            fold_w1.append(w1_k.tolist())
            fold_w2.append(w2_k.tolist())

            p1_va_r = P1_va @ w1_k
            p2_va_r = P2_va @ w2_k
            raw_mono_viols += int(np.sum(p2_va_r > p1_va_r))
            p1_va, p2_va = enforce_ordinal_monotonicity(p1_va_r, p2_va_r)
            p1_tr_fit, p2_tr_fit = enforce_ordinal_monotonicity(P1_tr @ w1_k, P2_tr @ w2_k)

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va

            # Tune (t1, t2) strictly on inner-OOF ensemble predictions of folds != k
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_in_oof, p2_in_oof, y_tr, T1_GRID, T2_GRID)
            fold_cutoffs.append([float(t1_k), float(t2_k)])
            fold_tr_true.append(y_tr)
            fold_tr_preds.append(predict_ordinal_cutoffs(p1_tr_fit, p2_tr_fit, t1_k, t2_k))
            fold_va_preds.append(predict_ordinal_cutoffs(p1_va, p2_va, t1_k, t2_k))

        assert np.all(p2_oof <= p1_oof + 1e-12), "Simplex monotonicity violation!"
        res = evaluate_cv_predictions(y_3class, folds, fold_tr_true, fold_tr_preds, fold_va_preds)
        tr_accs = [float(np.mean(yt == yp)) for yt, yp in zip(fold_tr_true, fold_tr_preds)]
        cal_m = ordinal_cal_metrics(y1_all, y2_all, p1_oof, p2_oof)

        # Full-OOF fit (using full selected-calibrated OOF) for locked Step 6B weights
        P1_full = np.column_stack([cal_oof_selected[b][:, 0] for b in branch_keys])
        P2_full = np.column_stack([cal_oof_selected[b][:, 1] for b in branch_keys])
        if per_threshold:
            w1_full = fit_simplex_weights_1d(P1_full, y1_all)
            w2_full = fit_simplex_weights_1d(P2_full, y2_all)
        else:
            w_full = fit_simplex_weights_shared(P1_full, P2_full, y1_all, y2_all)
            w1_full, w2_full = w_full, w_full

        return {
            "per_threshold": per_threshold,
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32),
            "train_macro_f1": res["train_macro_f1"],
            "val_macro_f1": res["val_macro_f1"],
            "val_macro_f1_std": res["val_macro_f1_std"],
            "medium_f1": res["medium_f1"],
            "train_val_gap": res["train_val_gap"],
            "qwk": res["qwk"],
            "severe_err_rate": res["severe_err_rate"],
            "train_accuracy": float(np.mean(tr_accs)),
            "val_accuracy": res["val_accuracy"],
            "cal_metrics": cal_m,
            "raw_mono_viol_count": raw_mono_viols,
            "fold_w1": fold_w1,
            "fold_w2": fold_w2,
            "mean_w1": np.mean(fold_w1, axis=0).tolist(),
            "mean_w2": np.mean(fold_w2, axis=0).tolist(),
            "full_w1": w1_full.tolist(),
            "full_w2": w2_full.tolist(),
            "fold_cutoffs": fold_cutoffs,
            "median_cutoffs": [
                float(np.median([c[0] for c in fold_cutoffs])),
                float(np.median([c[1] for c in fold_cutoffs])),
            ],
            "per_fold": res["per_fold"],
        }

    simplex_per_thr = run_simplex_nested(per_threshold=True)
    simplex_shared = run_simplex_nested(per_threshold=False)

    print("Simplex Blend Variants (Nested 5-Fold CV):")
    for tag, r in [("Simplex (per-threshold w1,w2)", simplex_per_thr), ("Simplex (shared w)", simplex_shared)]:
        print(
            f"  {tag:32s} | VaF1={r['val_macro_f1']:.4f}±{r['val_macro_f1_std']:.4f} | "
            f"VaAcc={r['val_accuracy']:.4f} | MedF1={r['medium_f1']:.4f} | QWK={r['qwk']:.4f} | "
            f"Sev={r['severe_err_rate']*100:.2f}% | Gap={r['train_val_gap']:.4f} | "
            f"LL={r['cal_metrics']['ll_mean']:.5f} | Brier={r['cal_metrics']['brier_mean']:.5f}"
        )

    # Pick best simplex variant (higher Val Macro F1; tie-break by lower Log-loss)
    simplex_best = max(
        [simplex_per_thr, simplex_shared],
        key=lambda r: (round(r["val_macro_f1"], 5), -r["cal_metrics"]["ll_mean"]),
    )
    simplex_variant_name = "per_threshold_w1_w2" if simplex_best["per_threshold"] else "shared_w"

    # -------------------------------------------------------------------------
    # Method B: L2-Regularized Logistic Regression Stacking on Calibrated Logits
    # (compare 4-logit per-threshold vs 8-logit cross-threshold, C tuned strictly inside inner CV)
    # -------------------------------------------------------------------------
    def run_lr_stack_nested(use_both_thresholds: bool = False) -> dict[str, Any]:
        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        fold_c1, fold_c2 = [], []
        fold_coef1, fold_int1 = [], []
        fold_coef2, fold_int2 = [], []
        fold_tr_true, fold_tr_preds, fold_va_preds, fold_cutoffs = [], [], [], []
        raw_mono_viols = 0

        for k, fc in enumerate(nested_cal_cache):
            tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
            X1_tr = fc["Zboth_tr"] if use_both_thresholds else fc["Z1_tr"]
            X2_tr = fc["Zboth_tr"] if use_both_thresholds else fc["Z2_tr"]
            X1_va = fc["Zboth_va"] if use_both_thresholds else fc["Z1_va"]
            X2_va = fc["Zboth_va"] if use_both_thresholds else fc["Z2_va"]
            y1_tr, y2_tr, y_tr = fc["y1_tr"], fc["y2_tr"], fc["y_tr"]
            folds_tr = fc["folds_tr"]
            inner_ids = [f for f in range(N_SPLITS) if f != k]

            # Inner 4-fold CV to select C1, C2 strictly on tr_idx (minimizing inner-OOF log-loss)
            best_c1, best_ll1, best_p1_in = STACK_C_GRID[0], float("inf"), None
            best_c2, best_ll2, best_p2_in = STACK_C_GRID[0], float("inf"), None

            for c_val in STACK_C_GRID:
                p1_in = np.empty(len(tr_idx), dtype=np.float64)
                p2_in = np.empty(len(tr_idx), dtype=np.float64)
                for m in inner_ids:
                    fit_m = folds_tr != m
                    ev_m = folds_tr == m
                    m1 = make_l2_lr(c_val).fit(X1_tr[fit_m], y1_tr[fit_m])
                    m2 = make_l2_lr(c_val).fit(X2_tr[fit_m], y2_tr[fit_m])
                    p1_in[ev_m] = m1.predict_proba(X1_tr[ev_m])[:, 1]
                    p2_in[ev_m] = m2.predict_proba(X2_tr[ev_m])[:, 1]
                ll1 = float(log_loss(y1_tr, np.clip(p1_in, 1e-7, 1.0 - 1e-7)))
                ll2 = float(log_loss(y2_tr, np.clip(p2_in, 1e-7, 1.0 - 1e-7)))
                if ll1 < best_ll1:
                    best_ll1, best_c1, best_p1_in = ll1, c_val, p1_in
                if ll2 < best_ll2:
                    best_ll2, best_c2, best_p2_in = ll2, c_val, p2_in

            fold_c1.append(float(best_c1))
            fold_c2.append(float(best_c2))

            clf1 = make_l2_lr(best_c1).fit(X1_tr, y1_tr)
            clf2 = make_l2_lr(best_c2).fit(X2_tr, y2_tr)
            fold_coef1.append(clf1.coef_.ravel().tolist())
            fold_int1.append(float(clf1.intercept_[0]))
            fold_coef2.append(clf2.coef_.ravel().tolist())
            fold_int2.append(float(clf2.intercept_[0]))

            p1_va_r = clf1.predict_proba(X1_va)[:, 1]
            p2_va_r = clf2.predict_proba(X2_va)[:, 1]
            raw_mono_viols += int(np.sum(p2_va_r > p1_va_r))
            p1_va, p2_va = enforce_ordinal_monotonicity(p1_va_r, p2_va_r)
            p1_tr_fit, p2_tr_fit = enforce_ordinal_monotonicity(
                clf1.predict_proba(X1_tr)[:, 1], clf2.predict_proba(X2_tr)[:, 1]
            )
            p1_in_m, p2_in_m = enforce_ordinal_monotonicity(best_p1_in, best_p2_in)

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va

            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_in_m, p2_in_m, y_tr, T1_GRID, T2_GRID)
            fold_cutoffs.append([float(t1_k), float(t2_k)])
            fold_tr_true.append(y_tr)
            fold_tr_preds.append(predict_ordinal_cutoffs(p1_tr_fit, p2_tr_fit, t1_k, t2_k))
            fold_va_preds.append(predict_ordinal_cutoffs(p1_va, p2_va, t1_k, t2_k))

        assert np.all(p2_oof <= p1_oof + 1e-12), "Stacking monotonicity violation!"
        res = evaluate_cv_predictions(y_3class, folds, fold_tr_true, fold_tr_preds, fold_va_preds)
        tr_accs = [float(np.mean(yt == yp)) for yt, yp in zip(fold_tr_true, fold_tr_preds)]
        cal_m = ordinal_cal_metrics(y1_all, y2_all, p1_oof, p2_oof)

        # Full-OOF fit using median selected C for locked Step 6B meta-learner
        Z1_full = np.column_stack([safe_logit(cal_oof_selected[b][:, 0]) for b in branch_keys])
        Z2_full = np.column_stack([safe_logit(cal_oof_selected[b][:, 1]) for b in branch_keys])
        X1_full = np.hstack([Z1_full, Z2_full]) if use_both_thresholds else Z1_full
        X2_full = np.hstack([Z1_full, Z2_full]) if use_both_thresholds else Z2_full
        med_c1 = float(np.median(fold_c1))
        med_c2 = float(np.median(fold_c2))
        full_clf1 = make_l2_lr(med_c1).fit(X1_full, y1_all)
        full_clf2 = make_l2_lr(med_c2).fit(X2_full, y2_all)

        feat_names = (
            [f"z1_{b}" for b in branch_keys] + [f"z2_{b}" for b in branch_keys]
            if use_both_thresholds
            else [f"z_{b}" for b in branch_keys]
        )

        return {
            "use_both_thresholds": use_both_thresholds,
            "feature_names": feat_names,
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32),
            "train_macro_f1": res["train_macro_f1"],
            "val_macro_f1": res["val_macro_f1"],
            "val_macro_f1_std": res["val_macro_f1_std"],
            "medium_f1": res["medium_f1"],
            "train_val_gap": res["train_val_gap"],
            "qwk": res["qwk"],
            "severe_err_rate": res["severe_err_rate"],
            "train_accuracy": float(np.mean(tr_accs)),
            "val_accuracy": res["val_accuracy"],
            "cal_metrics": cal_m,
            "raw_mono_viol_count": raw_mono_viols,
            "fold_c1": fold_c1,
            "fold_c2": fold_c2,
            "median_c1": med_c1,
            "median_c2": med_c2,
            "mean_coef1": np.mean(fold_coef1, axis=0).tolist(),
            "mean_intercept1": float(np.mean(fold_int1)),
            "mean_coef2": np.mean(fold_coef2, axis=0).tolist(),
            "mean_intercept2": float(np.mean(fold_int2)),
            "full_coef1": full_clf1.coef_.ravel().tolist(),
            "full_intercept1": float(full_clf1.intercept_[0]),
            "full_coef2": full_clf2.coef_.ravel().tolist(),
            "full_intercept2": float(full_clf2.intercept_[0]),
            "fold_cutoffs": fold_cutoffs,
            "median_cutoffs": [
                float(np.median([c[0] for c in fold_cutoffs])),
                float(np.median([c[1] for c in fold_cutoffs])),
            ],
            "per_fold": res["per_fold"],
        }

    stack_4logit = run_lr_stack_nested(use_both_thresholds=False)
    stack_8logit = run_lr_stack_nested(use_both_thresholds=True)

    print("\nL2 LR Stacking Variants on Calibrated Logits (Nested 5-Fold CV):")
    for tag, r in [("L2 LR Stack (4 logits/thr)", stack_4logit), ("L2 LR Stack (8 cross-thr logits)", stack_8logit)]:
        print(
            f"  {tag:32s} | VaF1={r['val_macro_f1']:.4f}±{r['val_macro_f1_std']:.4f} | "
            f"VaAcc={r['val_accuracy']:.4f} | MedF1={r['medium_f1']:.4f} | QWK={r['qwk']:.4f} | "
            f"Sev={r['severe_err_rate']*100:.2f}% | Gap={r['train_val_gap']:.4f} | "
            f"LL={r['cal_metrics']['ll_mean']:.5f} | Brier={r['cal_metrics']['brier_mean']:.5f}"
        )

    stack_best = max(
        [stack_4logit, stack_8logit],
        key=lambda r: (round(r["val_macro_f1"], 5), -r["cal_metrics"]["ll_mean"]),
    )
    stack_variant_name = "8_cross_threshold_logits" if stack_best["use_both_thresholds"] else "4_per_threshold_logits"

    # =========================================================================
    # PART 3: Select Final Winning Ensemble & Log to v2_experiment_tracker.csv
    # =========================================================================
    # Compare Simplex Blend vs L2 LR Stacking (top Val Macro F1; within ±0.001 prefer
    # lower Log-loss / lower Train-Val gap / higher QWK)
    ens_candidates = [
        ("v2_step6a_ens_simplex", f"Simplex Blend ({simplex_variant_name})", simplex_best),
        ("v2_step6a_ens_stack_lr", f"L2 LR Stack ({stack_variant_name})", stack_best),
    ]
    best_ens_f1 = max(item[2]["val_macro_f1"] for item in ens_candidates)
    close = [item for item in ens_candidates if (best_ens_f1 - item[2]["val_macro_f1"]) <= 0.001]
    close.sort(key=lambda item: (item[2]["cal_metrics"]["ll_mean"], item[2]["train_val_gap"], -item[2]["qwk"]))
    win_ens_id, win_ens_label, win_ens = close[0]

    print(f"\n>>> SELECTED FINAL STEP 6A ENSEMBLE: {win_ens_id} ({win_ens_label})")
    print(
        f"    Val Macro F1={win_ens['val_macro_f1']:.4f}±{win_ens['val_macro_f1_std']:.4f} | "
        f"Val Acc={win_ens['val_accuracy']:.4f} | Med F1={win_ens['medium_f1']:.4f} | "
        f"QWK={win_ens['qwk']:.4f} | Sev={win_ens['severe_err_rate']*100:.2f}% | "
        f"Gap={win_ens['train_val_gap']:.4f} | LL={win_ens['cal_metrics']['ll_mean']:.5f} | "
        f"Median Cutoffs={win_ens['median_cutoffs']}"
    )

    # Print final weights/coefficients & cutoffs for both ensembles
    print("\n--- Simplex Blend Weights & Cutoffs ---")
    print(f"  Variant         : {simplex_variant_name}")
    print("  5-fold mean w1  :", {b: round(v, 4) for b, v in zip(branch_keys, simplex_best["mean_w1"])})
    print("  5-fold mean w2  :", {b: round(v, 4) for b, v in zip(branch_keys, simplex_best["mean_w2"])})
    print("  Full-OOF w1     :", {b: round(v, 4) for b, v in zip(branch_keys, simplex_best["full_w1"])})
    print("  Full-OOF w2     :", {b: round(v, 4) for b, v in zip(branch_keys, simplex_best["full_w2"])})
    print(f"  Fold cutoffs    : {simplex_best['fold_cutoffs']} -> Median {simplex_best['median_cutoffs']}")

    print("\n--- L2 LR Stacking Coefficients & Cutoffs ---")
    print(f"  Variant         : {stack_variant_name}")
    print(f"  Fold C (p1/p2)  : {stack_best['fold_c1']} / {stack_best['fold_c2']} (median {stack_best['median_c1']}/{stack_best['median_c2']})")
    print(
        "  5-fold mean p1  :",
        {f: round(v, 4) for f, v in zip(stack_best["feature_names"], stack_best["mean_coef1"])},
        f"intercept={stack_best['mean_intercept1']:+.4f}",
    )
    print(
        "  5-fold mean p2  :",
        {f: round(v, 4) for f, v in zip(stack_best["feature_names"], stack_best["mean_coef2"])},
        f"intercept={stack_best['mean_intercept2']:+.4f}",
    )
    print(
        "  Full-OOF p1     :",
        {f: round(v, 4) for f, v in zip(stack_best["feature_names"], stack_best["full_coef1"])},
        f"intercept={stack_best['full_intercept1']:+.4f}",
    )
    print(
        "  Full-OOF p2     :",
        {f: round(v, 4) for f, v in zip(stack_best["feature_names"], stack_best["full_coef2"])},
        f"intercept={stack_best['full_intercept2']:+.4f}",
    )
    print(f"  Fold cutoffs    : {stack_best['fold_cutoffs']} -> Median {stack_best['median_cutoffs']}")

    # Log both ensembles to results/v2_experiment_tracker.csv (avoiding duplicate Step 6A rows)
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    step6a_ids = {"v2_step6a_ens_simplex", "v2_step6a_ens_stack_lr"}
    if tracker_before["exp_id"].isin(step6a_ids).any():
        tracker_before[~tracker_before["exp_id"].isin(step6a_ids)].to_csv(V2_TRACKER_CSV, index=False)

    cal_tag = ",".join(f"{b}:{best_cal_method[b]}" for b in branch_keys)
    for eid, elabel, eres in ens_candidates:
        dec = "keep" if eid == win_ens_id else "revert"
        summary = (
            f"v2 Step 6A Nested-CV {elabel} over 4 calibrated classical branches "
            f"({cal_tag}; mono-enforced, nested-CV cutoffs={eres['median_cutoffs']}; "
            f"LL={eres['cal_metrics']['ll_mean']:.4f}, Brier={eres['cal_metrics']['brier_mean']:.4f}, "
            f"ECE={eres['cal_metrics']['ece_mean']:.4f})"
        )
        log_v2_experiment(
            exp_id=eid,
            branch="ensemble",
            change_summary=summary,
            train_macro_f1=eres["train_macro_f1"],
            val_macro_f1=eres["val_macro_f1"],
            val_macro_f1_std=eres["val_macro_f1_std"],
            medium_f1=eres["medium_f1"],
            qwk=eres["qwk"],
            severe_err_rate=eres["severe_err_rate"],
            oof_probs=eres["probs_3c_oof"],
            decision=dec,
            expected_len=EXPECTED_TRAIN_ROWS,
            extra_oof_arrays={"cumul": eres["cumul_oof"]},
        )

    # Save best ensemble (23189, 2) OOF array
    best_oof_path = V2_OOF_DIR / "v2_step6a_ensemble_best_oof.npy"
    np.save(best_oof_path, win_ens["cumul_oof"])

    # =========================================================================
    # PART 4: Full Comparison Table & Pairwise OOF Correlation Matrix
    # =========================================================================
    print("\n" + "=" * 92)
    print("PART 4: INDIVIDUAL BRANCHES vs ENSEMBLES (STRICT NESTED 5-FOLD CV)")
    print("=" * 92)

    comp_rows = []
    for key in branch_keys:
        # Both raw (already reported) and calibrated individual branch metrics
        m_cfg = branch_cfgs[key]["metrics_nested_cv"]
        raw_cm = cal_audit[key]["metrics_by_method"]["raw"]
        cal_eval = evaluate_oof_with_nested_cutoffs(
            cal_oof_selected[key][:, 0], cal_oof_selected[key][:, 1], y_3class, folds, outer_splits
        )
        comp_rows.append(
            {
                "Model": f"{branch_labels[key]} ({branch_cfgs[key]['exp_id']})",
                "Val Acc": m_cfg["val_accuracy"],
                "Val Macro F1": f"{m_cfg['val_macro_f1']:.4f} ± {m_cfg['val_macro_f1_std']:.4f}",
                "Medium F1": m_cfg["medium_f1"],
                "QWK": m_cfg["qwk"],
                "Severe Err %": m_cfg["severe_err_rate"] * 100.0,
                "Mean LL": raw_cm["ll_mean"],
                "Mean ECE": raw_cm["ece_mean"],
                "Cal Val F1": cal_eval["val_macro_f1"],
            }
        )

    for eid, elabel, eres in ens_candidates:
        star = " [LOCKED]" if eid == win_ens_id else ""
        comp_rows.append(
            {
                "Model": f"{elabel}{star}",
                "Val Acc": eres["val_accuracy"],
                "Val Macro F1": f"{eres['val_macro_f1']:.4f} ± {eres['val_macro_f1_std']:.4f}",
                "Medium F1": eres["medium_f1"],
                "QWK": eres["qwk"],
                "Severe Err %": eres["severe_err_rate"] * 100.0,
                "Mean LL": eres["cal_metrics"]["ll_mean"],
                "Mean ECE": eres["cal_metrics"]["ece_mean"],
                "Cal Val F1": eres["val_macro_f1"],
            }
        )
    print(pd.DataFrame(comp_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Pairwise OOF correlation across calibrated branches
    corr_p1 = pd.DataFrame({branch_labels[b]: cal_oof_selected[b][:, 0] for b in branch_keys}).corr()
    corr_p2 = pd.DataFrame({branch_labels[b]: cal_oof_selected[b][:, 1] for b in branch_keys}).corr()
    print("\n=== Calibrated OOF Pairwise Pearson Correlation: p1 = P(y >= 1) ===")
    print(corr_p1.round(4).to_string())
    print("\n=== Calibrated OOF Pairwise Pearson Correlation: p2 = P(y >= 2) ===")
    print(corr_p2.round(4).to_string())

    # =========================================================================
    # PART 5: Save Locked Step 6A Ensemble Config JSON for Step 6B Approval
    # =========================================================================
    def strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("cumul_oof", "probs_3c_oof")}

    locked_config = {
        "step": "v2_step6a_classical_ensemble",
        "selected_ensemble_id": win_ens_id,
        "selected_ensemble_label": win_ens_label,
        "best_oof_path": "results/v2_oof/v2_step6a_ensemble_best_oof.npy",
        "best_oof_shape": list(win_ens["cumul_oof"].shape),
        "best_oof_dtype": "float32",
        "held_out_test_touched": False,
        "cv_protocol": {
            "folds_path": "artifacts/v2_cv_folds.npy",
            "folds_sha256": folds_sha_before,
            "n_splits": N_SPLITS,
            "n_train_rows": EXPECTED_TRAIN_ROWS,
            "nested_cv_levels": "2-level strict nested CV (outer 5-fold, inner 4-fold for calibration, stacking C, and (t1,t2) cutoffs)",
        },
        "branches": [
            {
                "key": key,
                "label": branch_labels[key],
                "exp_id": branch_cfgs[key]["exp_id"],
                "oof_path": f"results/v2_oof/{oof_file}",
                "config_path": f"results/v2_oof/{cfg_file}",
                "selected_calibration": best_cal_method[key],
                "full_oof_calibrator_params": cal_audit[key]["full_oof_calibrator_params"],
            }
            for key, _, oof_file, cfg_file in BRANCH_SPECS
        ],
        "calibration_audit": cal_audit,
        "simplex_blend": {
            "exp_id": "v2_step6a_ens_simplex",
            "selected_variant": simplex_variant_name,
            "result": strip_arrays(simplex_best),
            "per_threshold_result": strip_arrays(simplex_per_thr),
            "shared_result": strip_arrays(simplex_shared),
        },
        "lr_stacking": {
            "exp_id": "v2_step6a_ens_stack_lr",
            "selected_variant": stack_variant_name,
            "result": strip_arrays(stack_best),
            "four_logit_result": strip_arrays(stack_4logit),
            "eight_logit_result": strip_arrays(stack_8logit),
        },
        "locked_step6b_inference_spec": {
            "ensemble_type": "simplex" if win_ens_id == "v2_step6a_ens_simplex" else "lr_stack",
            "branch_order": branch_keys,
            "per_branch_calibrators_full_oof": {
                b: cal_audit[b]["full_oof_calibrator_params"] for b in branch_keys
            },
            "simplex_weights_full_oof": {
                "w1": dict(zip(branch_keys, [round(x, 6) for x in simplex_best["full_w1"]])),
                "w2": dict(zip(branch_keys, [round(x, 6) for x in simplex_best["full_w2"]])),
            },
            "lr_stack_params_full_oof": {
                "variant": stack_variant_name,
                "feature_names": stack_best["feature_names"],
                "c1": stack_best["median_c1"],
                "c2": stack_best["median_c2"],
                "coef1": [round(x, 6) for x in stack_best["full_coef1"]],
                "intercept1": round(stack_best["full_intercept1"], 6),
                "coef2": [round(x, 6) for x in stack_best["full_coef2"]],
                "intercept2": round(stack_best["full_intercept2"], 6),
            },
            "monotonicity_enforcement": "enforce_ordinal_monotonicity (isotonic midpoint p2 <= p1)",
            "locked_cutoffs_median": win_ens["median_cutoffs"],
            "locked_cutoffs_per_fold": win_ens["fold_cutoffs"],
        },
        "oof_correlations_calibrated": {
            "p1": corr_p1.round(6).to_dict(),
            "p2": corr_p2.round(6).to_dict(),
        },
    }

    cfg_out_path = V2_OOF_DIR / "v2_step6a_ensemble_locked_config.json"
    cfg_out_path.write_text(json.dumps(locked_config, indent=2), encoding="utf-8")

    folds_sha_after = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    assert folds_sha_before == folds_sha_after, "v2_cv_folds.npy modified!"

    print(f"\nSaved locked Step 6A config : {cfg_out_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved best ensemble OOF     : {best_oof_path.relative_to(PROJECT_ROOT)} {win_ens['cumul_oof'].shape}")
    print(f"Locked folds SHA-256 intact : {folds_sha_after}")
    print(f"Total runtime               : {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
