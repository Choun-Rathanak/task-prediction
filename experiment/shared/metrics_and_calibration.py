"""Shared 3-class ordinal metrics, calibration, threshold tuning, and prior-shift tools."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["Easy", "Medium", "Hard"]


# ---------------------------------------------------------------------------
# Probability & Logit Conversions
# ---------------------------------------------------------------------------
def clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def probs_to_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = clip_probs(p, eps=eps)
    return np.log(p_c / (1.0 - p_c))


def ordinal_logits_to_probs(logits_2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert raw 2-logit Frank & Hall ordinal outputs to (p_ge, probs_3, raw_mono_viol_pct)."""
    z = np.asarray(logits_2, dtype=np.float64)
    p1 = expit(z[:, 0])
    p2_raw = expit(z[:, 1])
    viol_pct = float((p2_raw > p1).mean() * 100.0)
    p2 = np.minimum(p1, p2_raw)
    p_ge = np.column_stack([p1, p2])
    p_easy = np.clip(1.0 - p1, 0.0, 1.0)
    p_med = np.clip(p1 - p2, 0.0, 1.0)
    p_hard = np.clip(p2, 0.0, 1.0)
    probs_3 = np.column_stack([p_easy, p_med, p_hard])
    probs_3 = probs_3 / np.maximum(probs_3.sum(axis=1, keepdims=True), 1e-12)
    return p_ge, probs_3, viol_pct


def softmax_logits_to_probs(logits_3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw 3-class logits to (p_ge, probs_3)."""
    probs_3 = softmax(np.asarray(logits_3, dtype=np.float64), axis=1)
    p1 = np.clip(probs_3[:, 1] + probs_3[:, 2], 0.0, 1.0)
    p2 = np.clip(probs_3[:, 2], 0.0, 1.0)
    p_ge = np.column_stack([p1, np.minimum(p1, p2)])
    return p_ge, probs_3


def probs_3_to_p_ge(probs_3: np.ndarray) -> np.ndarray:
    p = np.asarray(probs_3, dtype=np.float64)
    p1 = np.clip(p[:, 1] + p[:, 2], 0.0, 1.0)
    p2 = np.clip(p[:, 2], 0.0, 1.0)
    return np.column_stack([p1, np.minimum(p1, p2)])


def p_ge_to_probs_3(p_ge: np.ndarray) -> np.ndarray:
    p1 = np.clip(p_ge[:, 0], 0.0, 1.0)
    p2 = np.minimum(p1, np.clip(p_ge[:, 1], 0.0, 1.0))
    probs_3 = np.column_stack([1.0 - p1, p1 - p2, p2])
    probs_3 = np.clip(probs_3, 1e-12, 1.0)
    return probs_3 / probs_3.sum(axis=1, keepdims=True)


def probs_3_to_expected_score(probs_3: np.ndarray) -> np.ndarray:
    """Continuous ordinal difficulty score s = 0*P(Easy) + 1*P(Medium) + 2*P(Hard)."""
    p = np.asarray(probs_3, dtype=np.float64)
    return p[:, 1] + 2.0 * p[:, 2]


# ---------------------------------------------------------------------------
# Decision Rules & Metrics
# ---------------------------------------------------------------------------
def predict_ordinal_cutoffs(p_ge: np.ndarray, c1: float = 0.50, c2: float = 0.50) -> np.ndarray:
    p1 = p_ge[:, 0]
    p2 = np.minimum(p1, p_ge[:, 1])
    return np.where(p2 >= c2, 2, np.where(p1 >= c1, 1, 0)).astype(np.int32)


def predict_expected_cutoffs(scores: np.ndarray, t1: float = 0.50, t2: float = 1.50) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return np.where(s >= t2, 2, np.where(s >= t1, 1, 0)).astype(np.int32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y_t, y_p, weights="quadratic"))
    prec, rec, f1c, _ = precision_recall_fscore_support(
        y_t, y_p, labels=CLASS_LABELS, average=None, zero_division=0
    )
    diffs = np.abs(y_t - y_p)
    cm = confusion_matrix(y_t, y_p, labels=CLASS_LABELS).tolist()
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "easy_f1": float(f1c[0]),
        "medium_f1": float(f1c[1]),
        "hard_f1": float(f1c[2]),
        "easy_recall": float(rec[0]),
        "medium_recall": float(rec[1]),
        "hard_recall": float(rec[2]),
        "easy_precision": float(prec[0]),
        "medium_precision": float(prec[1]),
        "hard_precision": float(prec[2]),
        "qwk": qwk,
        "severe_err_rate": float((diffs == 2).mean()),
        "adj_err_rate": float((diffs == 1).mean()),
        "confusion_matrix": cm,
    }


def compute_multiclass_calibration_metrics(probs_3: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Compute multiclass NLL, multiclass Brier score, and confidence ECE."""
    p = clip_probs(probs_3, eps=1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=np.int32)
    nll = float(log_loss(y, p, labels=CLASS_LABELS))

    y_oh = np.eye(3, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))

    return {"nll": nll, "brier": brier, "ece": float(ece)}


# ---------------------------------------------------------------------------
# Strict In-Fold Calibration (Temperature Scaling & Platt Scaling)
# ---------------------------------------------------------------------------
def fit_temperature_3class(logits_3: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on raw 3-class logits minimizing NLL."""
    z = np.asarray(logits_3, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int32)

    def nll_obj(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        lsm = log_softmax(z / t, axis=1)
        return float(-np.mean(lsm[np.arange(len(y)), y]))

    res = minimize(nll_obj, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -3.0, 3.0)))


def fit_temperature_probs3(probs_3: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on log(probs_3) minimizing 3-class NLL."""
    log_p = np.log(clip_probs(probs_3, eps=1e-7))
    return fit_temperature_3class(log_p, y_true)


def apply_temperature_probs3(probs_3: np.ndarray, temperature: float) -> np.ndarray:
    log_p = np.log(clip_probs(probs_3, eps=1e-7))
    return softmax(log_p / float(temperature), axis=1)


def fit_temperature_ordinal_2logit(logits_2: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit per-threshold temperatures (T1, T2) minimizing binary NLL on y>=1 and y>=2."""
    z = np.asarray(logits_2, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int32)
    temps = []
    for k, thresh in enumerate([1, 2]):
        yk = (y >= thresh).astype(np.float64)
        zk = z[:, k]

        def obj(log_t: np.ndarray) -> float:
            t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
            pk = clip_probs(expit(zk / t), eps=1e-7)
            return float(-np.mean(yk * np.log(pk) + (1.0 - yk) * np.log(1.0 - pk)))

        res = minimize(obj, x0=np.array([0.0]), method="BFGS")
        temps.append(float(np.exp(np.clip(res.x[0], -3.0, 3.0))))
    return temps[0], temps[1]


def fit_platt_ordinal_2logit(logits_2: np.ndarray, y_true: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Fit Platt calibration (a_k, b_k) per ordinal threshold minimizing binary NLL."""
    z = np.asarray(logits_2, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int32)
    params = []
    for k, thresh in enumerate([1, 2]):
        yk = (y >= thresh).astype(np.float64)
        zk = z[:, k]

        def obj(ab: np.ndarray) -> float:
            a, b = float(ab[0]), float(ab[1])
            pk = clip_probs(expit(a * zk + b), eps=1e-7)
            return float(-np.mean(yk * np.log(pk) + (1.0 - yk) * np.log(1.0 - pk)) + 1e-4 * (a - 1.0) ** 2 + 1e-4 * b ** 2)

        res = minimize(obj, x0=np.array([1.0, 0.0]), method="BFGS")
        params.append((float(res.x[0]), float(res.x[1])))
    return params[0], params[1]


def apply_platt_ordinal_2logit(
    logits_2: np.ndarray,
    params: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits_2, dtype=np.float64)
    (a1, b1), (a2, b2) = params
    cal_logits = np.column_stack([a1 * z[:, 0] + b1, a2 * z[:, 1] + b2])
    p_ge, probs_3, _ = ordinal_logits_to_probs(cal_logits)
    return p_ge, probs_3


# ---------------------------------------------------------------------------
# Fast Strict In-Fold Threshold Optimizers (Macro F1 with QWK tie-break)
# ---------------------------------------------------------------------------
def tune_expected_cutoffs(
    scores: np.ndarray,
    y_true: np.ndarray,
    t1_grid: np.ndarray | None = None,
    t2_grid: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Coarse-to-fine grid search for (t1, t2) on expected score s in [0, 2]."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int32)
    if t1_grid is None:
        t1_grid = np.linspace(0.45, 0.95, 26)
    if t2_grid is None:
        t2_grid = np.linspace(1.05, 1.55, 26)

    best_f1 = -1.0
    best_qwk = -1.0
    best_pair = (0.67, 1.33)

    for t1 in t1_grid:
        for t2 in t2_grid:
            if t2 <= t1 + 0.05:
                continue
            pred = np.where(s >= t2, 2, np.where(s >= t1, 1, 0))
            f1 = float(f1_score(y, pred, average="macro", zero_division=0))
            if f1 > best_f1 + 1e-7:
                best_f1 = f1
                best_qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                best_pair = (float(t1), float(t2))
            elif abs(f1 - best_f1) <= 1e-7:
                qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_pair = (float(t1), float(t2))

    # Fine refinement around best_pair
    t1_c, t2_c = best_pair
    for t1 in np.linspace(max(0.25, t1_c - 0.04), min(1.10, t1_c + 0.04), 17):
        for t2 in np.linspace(max(0.90, t2_c - 0.04), min(1.75, t2_c + 0.04), 17):
            if t2 <= t1 + 0.05:
                continue
            pred = np.where(s >= t2, 2, np.where(s >= t1, 1, 0))
            f1 = float(f1_score(y, pred, average="macro", zero_division=0))
            if f1 > best_f1 + 1e-7:
                best_f1 = f1
                best_qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                best_pair = (float(t1), float(t2))
            elif abs(f1 - best_f1) <= 1e-7:
                qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_pair = (float(t1), float(t2))

    return best_pair[0], best_pair[1], best_f1


def tune_ordinal_cutoffs(
    p_ge: np.ndarray,
    y_true: np.ndarray,
    c1_grid: np.ndarray | None = None,
    c2_grid: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Grid search for Frank & Hall cutoffs (c1, c2) on cumulative probs [P(y>=1), P(y>=2)]."""
    p1 = np.asarray(p_ge[:, 0], dtype=np.float64)
    p2 = np.minimum(p1, np.asarray(p_ge[:, 1], dtype=np.float64))
    y = np.asarray(y_true, dtype=np.int32)
    if c1_grid is None:
        c1_grid = np.linspace(0.36, 0.66, 31)
    if c2_grid is None:
        c2_grid = np.linspace(0.34, 0.64, 31)

    best_f1 = -1.0
    best_qwk = -1.0
    best_pair = (0.50, 0.50)

    for c1 in c1_grid:
        for c2 in c2_grid:
            pred = np.where(p2 >= c2, 2, np.where(p1 >= c1, 1, 0))
            f1 = float(f1_score(y, pred, average="macro", zero_division=0))
            if f1 > best_f1 + 1e-7:
                best_f1 = f1
                best_qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                best_pair = (float(c1), float(c2))
            elif abs(f1 - best_f1) <= 1e-7:
                qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_pair = (float(c1), float(c2))

    return best_pair[0], best_pair[1], best_f1


def nested_cv_evaluate_probs(
    probs_3: np.ndarray,
    p_ge: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Strictly nested-CV evaluation of argmax, expected-score cutoffs, and 2-threshold cutoffs."""
    n = len(y_true)
    pred_argmax = probs_3.argmax(axis=1)
    pred_exp = np.zeros(n, dtype=np.int32)
    pred_ord = np.zeros(n, dtype=np.int32)
    exp_cutoffs: list[tuple[float, float]] = []
    ord_cutoffs: list[tuple[float, float]] = []
    scores = probs_3_to_expected_score(probs_3)

    unique_folds = sorted(int(f) for f in np.unique(folds))
    for k in unique_folds:
        tr = folds != k
        va = folds == k
        t1, t2, _ = tune_expected_cutoffs(scores[tr], y_true[tr])
        c1, c2, _ = tune_ordinal_cutoffs(p_ge[tr], y_true[tr])
        exp_cutoffs.append((round(t1, 4), round(t2, 4)))
        ord_cutoffs.append((round(c1, 4), round(c2, 4)))
        pred_exp[va] = predict_expected_cutoffs(scores[va], t1, t2)
        pred_ord[va] = predict_ordinal_cutoffs(p_ge[va], c1, c2)

    fold_f1_exp = [float(f1_score(y_true[folds == k], pred_exp[folds == k], average="macro")) for k in unique_folds]
    fold_f1_ord = [float(f1_score(y_true[folds == k], pred_ord[folds == k], average="macro")) for k in unique_folds]
    return {
        "argmax": compute_metrics(y_true, pred_argmax),
        "expected_cutoffs": {
            **compute_metrics(y_true, pred_exp),
            "fold_f1_std": float(np.std(fold_f1_exp, ddof=0)),
            "per_fold_cutoffs": exp_cutoffs,
            "median_cutoffs": [
                round(float(np.median([c[0] for c in exp_cutoffs])), 4),
                round(float(np.median([c[1] for c in exp_cutoffs])), 4),
            ],
        },
        "ordinal_cutoffs": {
            **compute_metrics(y_true, pred_ord),
            "fold_f1_std": float(np.std(fold_f1_ord, ddof=0)),
            "per_fold_cutoffs": ord_cutoffs,
            "median_cutoffs": [
                round(float(np.median([c[0] for c in ord_cutoffs])), 4),
                round(float(np.median([c[1] for c in ord_cutoffs])), 4),
            ],
        },
        "calibration": compute_multiclass_calibration_metrics(probs_3, y_true),
    }


# ---------------------------------------------------------------------------
# Unsupervised EM Prior-Shift Adaptation (Saerens et al., 2002)
# ---------------------------------------------------------------------------
def saerens_em_prior_shift(
    probs_3: np.ndarray,
    pi_train: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Unsupervised EM label-shift correction (Saerens, Latinne, Decaestecker 2002).

    Uses ONLY the unlabeled target/validation posterior probabilities ``probs_3``
    and the training-fold class prior ``pi_train`` (ZERO target labels touched).
    """
    p = clip_probs(probs_3, eps=1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    pi_tr = np.asarray(pi_train, dtype=np.float64)
    pi_tr = pi_tr / pi_tr.sum()

    pi_est = pi_tr.copy()
    q = p.copy()
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        ratios = np.clip(pi_est / np.maximum(pi_tr, 1e-12), 1e-6, 1e6)
        q_unnorm = p * ratios[None, :]
        q = q_unnorm / np.maximum(q_unnorm.sum(axis=1, keepdims=True), 1e-12)
        pi_next = q.mean(axis=0)
        pi_next = damping * pi_next + (1.0 - damping) * pi_est
        pi_next = np.clip(pi_next, 1e-4, 1.0)
        pi_next = pi_next / pi_next.sum()
        if float(np.max(np.abs(pi_next - pi_est))) < tol:
            pi_est = pi_next
            break
        pi_est = pi_next

    return q, pi_est, n_iter


def sample_prior_shifted_indices(
    y_val: np.ndarray,
    target_priors: tuple[float, float, float] = (0.20, 0.40, 0.40),
    seed: int = 42,
) -> np.ndarray:
    """Subsample validation fold indices to simulate class-prior shift without replacement."""
    rng = np.random.default_rng(seed)
    idx_by_c = [np.where(y_val == c)[0] for c in CLASS_LABELS]
    counts = np.array([len(ix) for ix in idx_by_c], dtype=np.float64)
    priors = np.asarray(target_priors, dtype=np.float64)
    priors = priors / priors.sum()
    # Largest total N achievable without replacement
    max_total = int(np.floor(np.min(counts / priors)))
    target_counts = [int(round(max_total * priors[c])) for c in CLASS_LABELS]
    chosen = [rng.choice(idx_by_c[c], size=min(target_counts[c], len(idx_by_c[c])), replace=False) for c in CLASS_LABELS]
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out
