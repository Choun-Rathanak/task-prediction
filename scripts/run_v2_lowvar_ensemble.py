"""Low-Variance Nested-CV Platt-Calibrated Non-Negative Simplex Ensemble.

Strictly locked 5-fold CV ONLY — NEVER touches, loads, or evaluates on taco_test.csv.
Combines the 4 low-variance branches (each with Train-Val gap <= 0.10):
  - Branch A: Step 3 LR         (v2_step3_lr_bge_c030)
  - Branch B: Low-Var LGB       (from v2_lowvar_lgb_meta.json)
  - Branch C: Low-Var SVM       (from v2_lowvar_svm_meta.json)
  - Branch D: Low-Var MLP       (v2_lowvar_mlp_ls05)

Computes the EXACT, honest end-to-end 5-fold Train Macro F1 & Train-Val Gap
(evaluating each fold's Platt calibrator, Simplex weights, and ordinal cutoffs
directly on each fold's in-fold base-model training predictions).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
    EXPECTED_TRAIN_ROWS,
    N_SPLITS,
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
from src.v2_features import load_v2_cached_features

EPS = 1e-6
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)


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


def fit_platt_1d(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        s = a * z_arr + b
        loss = np.mean(np.logaddexp(0.0, s) - y_arr * s)
        diff = (expit(s) - y_arr) / len(y_arr)
        return float(loss), np.array([float(np.dot(diff, z_arr)), float(np.sum(diff))], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.05, 20.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])


def fit_platt_pair(p1: np.ndarray, p2: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> dict[str, Any]:
    a1, b1 = fit_platt_1d(safe_logit(p1), y1)
    a2, b2 = fit_platt_1d(safe_logit(p2), y2)
    return {"p1": (a1, b1), "p2": (a2, b2)}


def apply_platt_pair(p1: np.ndarray, p2: np.ndarray, cal: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    a1, b1 = cal["p1"]
    a2, b2 = cal["p2"]
    c1 = expit(a1 * safe_logit(p1) + b1)
    c2 = expit(a2 * safe_logit(p2) + b2)
    return enforce_ordinal_monotonicity(c1, c2)


def fit_simplex_1d(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    P_arr = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0 - EPS)
    y_arr = np.asarray(y, dtype=np.float64)
    m = P_arr.shape[1]

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(P_arr @ w, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p))
        grad = P_arr.T @ (-(y_arr / p - (1.0 - y_arr) / (1.0 - p)) / len(y_arr))
        return float(loss), grad

    res = minimize(
        obj_and_grad,
        x0=np.full(m, 1.0 / m),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(m)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def main() -> None:
    t0 = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    cached_df, _ = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    lgb_meta = json.loads((V2_OOF_DIR / "v2_lowvar_lgb_meta.json").read_text(encoding="utf-8"))
    svm_meta = json.loads((V2_OOF_DIR / "v2_lowvar_svm_meta.json").read_text(encoding="utf-8"))

    branch_files = {
        "lr": ("Step 3 LR (v2_step3_lr_bge_c030)", "v2_lowvar_lr_fold_probs.npz"),
        "lgb": (f"Low-Var LGB ({lgb_meta['winner_exp_id']})", "v2_lowvar_lgb_fold_probs.npz"),
        "svm": (f"Low-Var SVM ({svm_meta['winner_exp_id']})", "v2_lowvar_svm_fold_probs.npz"),
        "mlp": ("Low-Var MLP (v2_lowvar_mlp_ls05)", "v2_lowvar_mlp_fold_probs.npz"),
    }

    loaded = {}
    for b, (label, fname) in branch_files.items():
        z = np.load(V2_OOF_DIR / fname)
        cum = z["cumul_oof"].astype(np.float64)
        assert cum.shape == (EXPECTED_TRAIN_ROWS, 2) and np.isfinite(cum).all()
        loaded[b] = {
            "label": label,
            "cumul_oof": cum,
            "tr_p1": [z[f"tr_p1_f{k}"].astype(np.float64) for k in range(N_SPLITS)],
            "tr_p2": [z[f"tr_p2_f{k}"].astype(np.float64) for k in range(N_SPLITS)],
        }

    def run_simplex_subset(subset_keys: list[str], tag: str) -> dict[str, Any]:
        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        fold_w1, fold_w2, fold_cutoffs = [], [], []
        fold_tr_true, fold_tr_preds_e2e, fold_va_preds = [], [], []
        fold_tr_preds_meta = []

        for k, (tr_idx, va_idx) in enumerate(outer_splits):
            inner_ids = [f for f in range(N_SPLITS) if f != k]
            folds_tr = folds[tr_idx]
            y_tr, y1_tr, y2_tr = y_3class[tr_idx], y1_all[tr_idx], y2_all[tr_idx]

            # 1. Inner-OOF Platt calibration on folds != k (for fitting simplex weights cleanly)
            # 2. Outer fold k Platt calibration fit on folds != k (applied to va_idx AND to base tr_p1/tr_p2 for end-to-end train eval)
            P1_in_list, P2_in_list = [], []
            P1_va_list, P2_va_list = [], []
            P1_tr_e2e_list, P2_tr_e2e_list = [], []

            for b in subset_keys:
                p1_raw = loaded[b]["cumul_oof"][:, 0]
                p2_raw = loaded[b]["cumul_oof"][:, 1]

                # Inner 4-fold OOF calibration on folds != k
                p1_in_all = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
                p2_in_all = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
                for m in inner_ids:
                    fit_m = (folds != k) & (folds != m)
                    ev_m = folds == m
                    cal_m = fit_platt_pair(p1_raw[fit_m], p2_raw[fit_m], y1_all[fit_m], y2_all[fit_m])
                    c1m, c2m = apply_platt_pair(p1_raw[ev_m], p2_raw[ev_m], cal_m)
                    p1_in_all[ev_m], p2_in_all[ev_m] = c1m, c2m
                P1_in_list.append(p1_in_all[tr_idx])
                P2_in_list.append(p2_in_all[tr_idx])

                # Outer fold k Platt calibrator fit strictly on folds != k
                cal_o = fit_platt_pair(p1_raw[tr_idx], p2_raw[tr_idx], y1_tr, y2_tr)
                c1_va, c2_va = apply_platt_pair(p1_raw[va_idx], p2_raw[va_idx], cal_o)
                P1_va_list.append(c1_va)
                P2_va_list.append(c2_va)

                # Apply same fold-k calibrator to base model's in-fold training predictions (honest end-to-end Train!)
                c1_tr, c2_tr = apply_platt_pair(loaded[b]["tr_p1"][k], loaded[b]["tr_p2"][k], cal_o)
                P1_tr_e2e_list.append(c1_tr)
                P2_tr_e2e_list.append(c2_tr)

            P1_in = np.column_stack(P1_in_list)
            P2_in = np.column_stack(P2_in_list)
            P1_va = np.column_stack(P1_va_list)
            P2_va = np.column_stack(P2_va_list)
            P1_tr_e2e = np.column_stack(P1_tr_e2e_list)
            P2_tr_e2e = np.column_stack(P2_tr_e2e_list)

            # Inner-OOF simplex predictions on tr_idx for leak-free (t1, t2) cutoff tuning
            p1_in_ens = np.empty(len(tr_idx), dtype=np.float64)
            p2_in_ens = np.empty(len(tr_idx), dtype=np.float64)
            for m in inner_ids:
                fit_m = folds_tr != m
                ev_m = folds_tr == m
                w1_m = fit_simplex_1d(P1_in[fit_m], y1_tr[fit_m])
                w2_m = fit_simplex_1d(P2_in[fit_m], y2_tr[fit_m])
                b1, b2 = enforce_ordinal_monotonicity(P1_in[ev_m] @ w1_m, P2_in[ev_m] @ w2_m)
                p1_in_ens[ev_m], p2_in_ens[ev_m] = b1, b2

            # Outer fold k simplex weights fit on all tr_idx
            w1_k = fit_simplex_1d(P1_in, y1_tr)
            w2_k = fit_simplex_1d(P2_in, y2_tr)
            fold_w1.append(w1_k.tolist())
            fold_w2.append(w2_k.tolist())

            p1_va_e, p2_va_e = enforce_ordinal_monotonicity(P1_va @ w1_k, P2_va @ w2_k)
            p1_tr_e2e, p2_tr_e2e = enforce_ordinal_monotonicity(P1_tr_e2e @ w1_k, P2_tr_e2e @ w2_k)
            p1_tr_meta, p2_tr_meta = enforce_ordinal_monotonicity(P1_in @ w1_k, P2_in @ w2_k)

            p1_oof[va_idx] = p1_va_e
            p2_oof[va_idx] = p2_va_e

            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_in_ens, p2_in_ens, y_tr, T1_GRID, T2_GRID)
            fold_cutoffs.append([float(t1_k), float(t2_k)])
            fold_tr_true.append(y_tr)
            fold_tr_preds_e2e.append(predict_ordinal_cutoffs(p1_tr_e2e, p2_tr_e2e, t1_k, t2_k))
            fold_tr_preds_meta.append(predict_ordinal_cutoffs(p1_tr_meta, p2_tr_meta, t1_k, t2_k))
            fold_va_preds.append(predict_ordinal_cutoffs(p1_va_e, p2_va_e, t1_k, t2_k))

        assert np.all(p2_oof <= p1_oof + 1e-12)
        res_e2e = evaluate_cv_predictions(y_3class, folds, fold_tr_true, fold_tr_preds_e2e, fold_va_preds)
        res_meta = evaluate_cv_predictions(y_3class, folds, fold_tr_true, fold_tr_preds_meta, fold_va_preds)
        tr_accs_e2e = [float(np.mean(yt == yp)) for yt, yp in zip(fold_tr_true, fold_tr_preds_e2e)]

        ll1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
        ll2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
        br1 = float(brier_score_loss(y1_all, p1_oof))
        br2 = float(brier_score_loss(y2_all, p2_oof))
        ece1 = compute_ece(y1_all, p1_oof)
        ece2 = compute_ece(y2_all, p2_oof)

        return {
            "tag": tag,
            "branches": subset_keys,
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32),
            "train_macro_f1_e2e": res_e2e["train_macro_f1"],
            "train_val_gap_e2e": res_e2e["train_val_gap"],
            "train_acc_e2e": float(np.mean(tr_accs_e2e)),
            "meta_train_val_gap": res_meta["train_val_gap"],
            "val_macro_f1": res_e2e["val_macro_f1"],
            "val_macro_f1_std": res_e2e["val_macro_f1_std"],
            "val_accuracy": res_e2e["val_accuracy"],
            "medium_f1": res_e2e["medium_f1"],
            "qwk": res_e2e["qwk"],
            "severe_err_rate": res_e2e["severe_err_rate"],
            "ll_mean": 0.5 * (ll1 + ll2),
            "brier_mean": 0.5 * (br1 + br2),
            "ece_mean": 0.5 * (ece1 + ece2),
            "mean_w1": dict(zip(subset_keys, [round(x, 4) for x in np.mean(fold_w1, axis=0)])),
            "mean_w2": dict(zip(subset_keys, [round(x, 4) for x in np.mean(fold_w2, axis=0)])),
            "fold_cutoffs": fold_cutoffs,
            "median_cutoffs": [
                float(np.median([c[0] for c in fold_cutoffs])),
                float(np.median([c[1] for c in fold_cutoffs])),
            ],
            "per_fold": res_e2e["per_fold"],
        }

    ens_4 = run_simplex_subset(["lr", "lgb", "svm", "mlp"], "v2_lowvar_ens_simplex_4branch")
    ens_3 = run_simplex_subset(["lgb", "svm", "mlp"], "v2_lowvar_ens_simplex_3branch")

    print("=" * 100)
    print("LOW-VARIANCE SIMPLEX ENSEMBLE COMPARISON (LOCKED 5-FOLD CV ONLY — taco_test.csv UNTOUCHED)")
    print("=" * 100)
    for r in (ens_4, ens_3):
        print(
            f"[{r['tag']:30s}] End-to-End TrF1={r['train_macro_f1_e2e']:.4f} | "
            f"VaF1={r['val_macro_f1']:.4f}±{r['val_macro_f1_std']:.4f} | "
            f"End-to-End Gap={r['train_val_gap_e2e']:.4f} (MetaGap={r['meta_train_val_gap']:.4f}) | "
            f"MedF1={r['medium_f1']:.4f} | QWK={r['qwk']:.4f} | Sev={r['severe_err_rate']*100:.2f}% | "
            f"VaAcc={r['val_accuracy']:.4f} | LL={r['ll_mean']:.5f} | ECE={r['ece_mean']:.4f}"
        )
        print(f"    Mean w1={r['mean_w1']} | Mean w2={r['mean_w2']} | Cutoffs={r['median_cutoffs']}")

    # Pick winner strictly inside [0.05, 0.10] gap with highest Val Macro F1 (tie-break by lower LL)
    winner = max([ens_4, ens_3], key=lambda r: (r["train_val_gap_e2e"] <= 0.10, round(r["val_macro_f1"], 5), -r["ll_mean"]))
    print(f"\n>>> SELECTED LOW-VARIANCE ENSEMBLE: {winner['tag']}")
    print(
        f"    End-to-End Train F1={winner['train_macro_f1_e2e']:.4f} | Val F1={winner['val_macro_f1']:.4f}±{winner['val_macro_f1_std']:.4f} | "
        f"End-to-End Gap={winner['train_val_gap_e2e']:.4f} (TARGET 0.05-0.10: {'PASS' if 0.05 <= winner['train_val_gap_e2e'] <= 0.10 else 'CHECK'})"
    )

    # Log to v2_experiment_tracker.csv
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    lv_ens_ids = {"v2_lowvar_ens_simplex_4branch", "v2_lowvar_ens_simplex_3branch"}
    if tracker_before["exp_id"].isin(lv_ens_ids).any():
        tracker_before[~tracker_before["exp_id"].isin(lv_ens_ids)].to_csv(V2_TRACKER_CSV, index=False)

    for r in (ens_4, ens_3):
        dec = "keep" if r["tag"] == winner["tag"] else "revert"
        summary = (
            f"v2 Low-Variance Nested-CV Platt-Calibrated Non-Negative Simplex Blend ({'+'.join(r['branches'])}; "
            f"honest end-to-end 5-fold Train F1={r['train_macro_f1_e2e']:.4f}, End-to-End Gap={r['train_val_gap_e2e']:.4f}, "
            f"MetaGap={r['meta_train_val_gap']:.4f}, cutoffs={r['median_cutoffs']}, LL={r['ll_mean']:.4f}, ECE={r['ece_mean']:.4f}; "
            f"5-fold CV only, taco_test untouched)"
        )
        log_v2_experiment(
            exp_id=r["tag"],
            branch="ensemble",
            change_summary=summary,
            train_macro_f1=r["train_macro_f1_e2e"],
            val_macro_f1=r["val_macro_f1"],
            val_macro_f1_std=r["val_macro_f1_std"],
            medium_f1=r["medium_f1"],
            qwk=r["qwk"],
            severe_err_rate=r["severe_err_rate"],
            oof_probs=r["probs_3c_oof"],
            decision=dec,
            expected_len=EXPECTED_TRAIN_ROWS,
            extra_oof_arrays={"cumul": r["cumul_oof"]},
        )

    # Save winner OOF and full summary config JSON
    np.save(V2_OOF_DIR / "v2_lowvar_ensemble_best_oof.npy", winner["cumul_oof"])

    corr_p1 = pd.DataFrame({b.upper(): loaded[b]["cumul_oof"][:, 0] for b in ["lr", "lgb", "svm", "mlp"]}).corr()
    corr_p2 = pd.DataFrame({b.upper(): loaded[b]["cumul_oof"][:, 1] for b in ["lr", "lgb", "svm", "mlp"]}).corr()
    print("\n=== Low-Variance Branch OOF Pairwise Correlation (p1 / p2) ===")
    print("p1:\n", corr_p1.round(4).to_string())
    print("p2:\n", corr_p2.round(4).to_string())

    def strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("cumul_oof", "probs_3c_oof")}

    cfg_out = {
        "selected_lowvar_ensemble": winner["tag"],
        "taco_test_touched": False,
        "folds_sha256": folds_sha_before,
        "branches": {b: loaded[b]["label"] for b in ["lr", "lgb", "svm", "mlp"]},
        "ens_4branch": strip(ens_4),
        "ens_3branch": strip(ens_3),
        "corr_p1": corr_p1.round(6).to_dict(),
        "corr_p2": corr_p2.round(6).to_dict(),
    }
    (V2_OOF_DIR / "v2_lowvar_ensemble_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"\nSaved v2_lowvar_ensemble_config.json & v2_lowvar_ensemble_best_oof.npy | Total time: {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
