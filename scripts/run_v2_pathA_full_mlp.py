"""Path A Option 1 (Pure 3-Class) — Uncompressed Full-Dim Regularized MLP + Simplex Blend.

Removes the PCA(128) bottleneck on Qwen3-Embedding-0.6B and BGE-base:
  Features (strictly in-fold):
    [1024-d Qwen3-0.6B (RMS-scaled) | 768-d BGE-base (RMS-scaled) |
     64-d SVD(clean_tfidf) (RMS-scaled) | 40 Domain (log1p+StandardScaler)] = 1,896 dims

Regularization (targeting Train-Val Macro F1 gap <= 0.10):
  - Input Dropout(0.30) + Bottleneck 1896 -> 256 -> 64 -> 2 (LayerNorm + SiLU)
  - Hidden Dropout(0.50, 0.45) + AdamW(lr=8e-4, wd=3e-2) + Label Smoothing(0.05)
  - 3-seed ensemble per fold (variance reduction) + strict 15% inner early stopping

Also evaluates strict 2-level nested-CV Platt-Calibrated Non-Negative Simplex Ensemble
combining Full-Dim MLP with cached Path A SVM (c005 / c008) & LGB OOFs.
NEVER touches, loads, or evaluates on taco_test.csv.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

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
    V2_ALL_LOG1P_FEATURES,
    V2_DOMAIN_FEATURES,
    add_v2_step5_interactions,
    load_v2_cached_features,
)

QWEN_EMB_PATH = ARTIFACTS_DIR / "train_qwen3_emb_06b.npy"
EPS = 1e-6
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)
SEEDS_PER_FOLD = [42, 1042, 2042]


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def build_clean_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=3000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=20000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_df=0.95, max_features=20000, sublinear_tf=True
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


class FullDimOrdinalMLP(nn.Module):
    def __init__(self, input_dim: int, in_drop: float = 0.30, h1_drop: float = 0.50, h2_drop: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(h1_drop),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(h2_drop),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    chunks = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device=device, dtype=torch.float32)
        chunks.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.vstack(chunks).astype(np.float64)


def train_one_seed(
    X_fit: np.ndarray,
    Y_fit_sm: np.ndarray,
    X_es: np.ndarray,
    Y_es_raw: np.ndarray,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, int, float]:
    set_all_seeds(seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit_sm)),
        batch_size=256,
        shuffle=True,
        generator=gen,
    )
    model = FullDimOrdinalMLP(input_dim=X_fit.shape[1], in_drop=0.30, h1_drop=0.50, h2_drop=0.45).to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    X_es_t = torch.from_numpy(X_es).to(device=device, dtype=torch.float32)
    Y_es_t = torch.from_numpy(Y_es_raw).to(device=device, dtype=torch.float32)

    best_loss, best_ep, no_imp = float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, 71):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            es_loss = float(crit(model(X_es_t), Y_es_t).item())
        sched.step(es_loss)
        if es_loss < best_loss - 1e-5:
            best_loss, best_ep, no_imp = es_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
            if no_imp >= 8:
                break
    model.load_state_dict(best_state)
    return model, best_ep, best_loss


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


def eval_nested_simplex(
    branch_oofs: dict[str, np.ndarray],
    y_3class: np.ndarray,
    folds: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    bkeys = list(branch_oofs.keys())
    y1_all, y2_all = make_ordinal_targets(y_3class)
    p1_ens = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    p2_ens = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    fold_w1, fold_w2, fold_cutoffs = [], [], []
    tr_y_l, tr_p_l, va_p_l = [], [], []

    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        inner_ids = [f for f in range(N_SPLITS) if f != k]
        folds_tr = folds[tr_idx]
        y_tr, y1_tr, y2_tr = y_3class[tr_idx], y1_all[tr_idx], y2_all[tr_idx]

        P1_in_l, P2_in_l, P1_va_l, P2_va_l = [], [], [], []
        for b in bkeys:
            pr1, pr2 = branch_oofs[b][:, 0], branch_oofs[b][:, 1]
            in1, in2 = np.empty(EXPECTED_TRAIN_ROWS), np.empty(EXPECTED_TRAIN_ROWS)
            for m in inner_ids:
                fm_mask, em_mask = (folds != k) & (folds != m), folds == m
                a1, b1 = fit_platt_1d(safe_logit(pr1[fm_mask]), y1_all[fm_mask])
                a2, b2 = fit_platt_1d(safe_logit(pr2[fm_mask]), y2_all[fm_mask])
                in1[em_mask], in2[em_mask] = enforce_ordinal_monotonicity(
                    expit(a1 * safe_logit(pr1[em_mask]) + b1), expit(a2 * safe_logit(pr2[em_mask]) + b2)
                )
            P1_in_l.append(in1[tr_idx])
            P2_in_l.append(in2[tr_idx])

            a1, b1 = fit_platt_1d(safe_logit(pr1[tr_idx]), y1_tr)
            a2, b2 = fit_platt_1d(safe_logit(pr2[tr_idx]), y2_tr)
            v1, v2 = enforce_ordinal_monotonicity(
                expit(a1 * safe_logit(pr1[va_idx]) + b1), expit(a2 * safe_logit(pr2[va_idx]) + b2)
            )
            P1_va_l.append(v1)
            P2_va_l.append(v2)

        P1_in, P2_in = np.column_stack(P1_in_l), np.column_stack(P2_in_l)
        P1_va, P2_va = np.column_stack(P1_va_l), np.column_stack(P2_va_l)

        p1_in_e, p2_in_e = np.empty(len(tr_idx)), np.empty(len(tr_idx))
        for m in inner_ids:
            fm_m, em_m = folds_tr != m, folds_tr == m
            w1_m, w2_m = fit_simplex_1d(P1_in[fm_m], y1_tr[fm_m]), fit_simplex_1d(P2_in[fm_m], y2_tr[fm_m])
            p1_in_e[em_m], p2_in_e[em_m] = enforce_ordinal_monotonicity(P1_in[em_m] @ w1_m, P2_in[em_m] @ w2_m)

        w1_k, w2_k = fit_simplex_1d(P1_in, y1_tr), fit_simplex_1d(P2_in, y2_tr)
        fold_w1.append(w1_k.tolist())
        fold_w2.append(w2_k.tolist())

        v1_e, v2_e = enforce_ordinal_monotonicity(P1_va @ w1_k, P2_va @ w2_k)
        m1_e, m2_e = enforce_ordinal_monotonicity(P1_in @ w1_k, P2_in @ w2_k)
        p1_ens[va_idx], p2_ens[va_idx] = v1_e, v2_e

        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_in_e, p2_in_e, y_tr, T1_GRID, T2_GRID)
        fold_cutoffs.append([float(t1_k), float(t2_k)])
        tr_y_l.append(y_tr)
        tr_p_l.append(predict_ordinal_cutoffs(m1_e, m2_e, t1_k, t2_k))
        va_p_l.append(predict_ordinal_cutoffs(v1_e, v2_e, t1_k, t2_k))

    res = evaluate_cv_predictions(y_3class, folds, tr_y_l, tr_p_l, va_p_l)
    ll_m = 0.5 * (log_loss(y1_all, np.clip(p1_ens, 1e-7, 1.0 - 1e-7)) + log_loss(y2_all, np.clip(p2_ens, 1e-7, 1.0 - 1e-7)))
    br_m = 0.5 * (brier_score_loss(y1_all, p1_ens) + brier_score_loss(y2_all, p2_ens))
    return {
        **res,
        "ll_mean": float(ll_m),
        "brier_mean": float(br_m),
        "mean_w1": dict(zip(bkeys, [round(x, 4) for x in np.mean(fold_w1, axis=0)])),
        "mean_w2": dict(zip(bkeys, [round(x, 4) for x in np.mean(fold_w2, axis=0)])),
        "median_cutoffs": [float(np.median([c[0] for c in fold_cutoffs])), float(np.median([c[1] for c in fold_cutoffs]))],
        "cumul_oof": np.column_stack([p1_ens, p2_ens]).astype(np.float32),
        "probs_3c": combine_ordinal_probas(p1_ens, p2_ens).astype(np.float32),
    }


def main() -> None:
    t0 = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS and feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_qwen = np.load(QWEN_EMB_PATH).astype(np.float32)
    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    assert X_qwen.shape == (EXPECTED_TRAIN_ROWS, 1024) and X_bge.shape == (EXPECTED_TRAIN_ROWS, 768)

    dom_40_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_40_df.columns)
    dom_prep = dom_40_df.copy()
    for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
        dom_prep[c] = np.log1p(np.maximum(dom_prep[c].to_numpy(dtype=np.float64), 0.0))
    X_dom_all = dom_prep.to_numpy(dtype=np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    label_smooth = 0.05

    print(f"=== Path A Option 1: Uncompressed 1,896-d MLP (3 seeds/fold, device={device}) ===", flush=True)
    p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    fold_tr_p1, fold_tr_p2, fold_tr_true, fold_eps = [], [], [], []

    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        tf = time.perf_counter()
        y_tr_all = y_3class[tr_idx]
        idx_loc = np.arange(len(y_tr_all))
        fit_loc, es_loc = train_test_split(idx_loc, test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k)

        tf_ct = build_clean_tfidf_ct()
        Xtf_tr = tf_ct.fit_transform(cached_df.iloc[tr_idx])
        Xtf_va = tf_ct.transform(cached_df.iloc[va_idx])
        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        Xs_tr = svd.fit_transform(Xtf_tr).astype(np.float32)
        Xs_va = svd.transform(Xtf_va).astype(np.float32)

        imp = SimpleImputer(strategy="median")
        D_tr_raw = imp.fit_transform(X_dom_all[tr_idx]).astype(np.float32)
        D_va_raw = imp.transform(X_dom_all[va_idx]).astype(np.float32)
        sc_dom = StandardScaler()
        D_tr = np.zeros_like(D_tr_raw)
        D_tr[fit_loc] = sc_dom.fit_transform(D_tr_raw[fit_loc]).astype(np.float32)
        D_tr[es_loc] = sc_dom.transform(D_tr_raw[es_loc]).astype(np.float32)
        D_va = sc_dom.transform(D_va_raw).astype(np.float32)

        # RMS-scale each block strictly on fit_loc so full 1024-d Qwen3 + 768-d BGE keep their natural geometry
        def rms_scale(tr_b: np.ndarray, va_b: np.ndarray, mult: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
            rms = float(np.sqrt(np.mean(tr_b[fit_loc] ** 2))) + 1e-6
            return (tr_b * (mult / rms)).astype(np.float32), (va_b * (mult / rms)).astype(np.float32)

        Xq_tr, Xq_va = rms_scale(X_qwen[tr_idx], X_qwen[va_idx], mult=1.0)
        Xb_tr, Xb_va = rms_scale(X_bge[tr_idx], X_bge[va_idx], mult=0.8)
        Xs_tr, Xs_va = rms_scale(Xs_tr, Xs_va, mult=0.8)
        D_tr, D_va = (D_tr * 0.6).astype(np.float32), (D_va * 0.6).astype(np.float32)

        X_tr_all = np.hstack([Xq_tr, Xb_tr, Xs_tr, D_tr]).astype(np.float32)
        X_va = np.hstack([Xq_va, Xb_va, Xs_va, D_va]).astype(np.float32)
        X_fit, X_es = X_tr_all[fit_loc], X_tr_all[es_loc]
        y_fit, y_es = y_tr_all[fit_loc], y_tr_all[es_loc]

        y1_fit, y2_fit = make_ordinal_targets(y_fit)
        y1_es, y2_es = make_ordinal_targets(y_es)
        Y_fit_sm = np.column_stack([y1_fit, y2_fit]).astype(np.float32) * (1.0 - label_smooth) + 0.5 * label_smooth
        Y_es_raw = np.column_stack([y1_es, y2_es]).astype(np.float32)

        tr_probs_acc = np.zeros((len(tr_idx), 2), dtype=np.float64)
        va_probs_acc = np.zeros((len(va_idx), 2), dtype=np.float64)
        seed_eps, seed_losses = [], []
        for s_base in SEEDS_PER_FOLD:
            m, ep, esl = train_one_seed(X_fit, Y_fit_sm, X_es, Y_es_raw, seed=s_base + k, device=device)
            tr_probs_acc += predict_proba(m, X_tr_all, device=device) / len(SEEDS_PER_FOLD)
            va_probs_acc += predict_proba(m, X_va, device=device) / len(SEEDS_PER_FOLD)
            seed_eps.append(ep)
            seed_losses.append(round(esl, 4))

        p1_tr, p2_tr = enforce_ordinal_monotonicity(tr_probs_acc[:, 0], tr_probs_acc[:, 1])
        p1_va, p2_va = enforce_ordinal_monotonicity(va_probs_acc[:, 0], va_probs_acc[:, 1])

        p1_oof[va_idx], p2_oof[va_idx] = p1_va, p2_va
        fold_tr_p1.append(p1_tr)
        fold_tr_p2.append(p2_tr)
        fold_tr_true.append(y_tr_all)
        fold_eps.append(seed_eps)
        print(f"  Fold {k}: eps={seed_eps}, es_loss={seed_losses} ({time.perf_counter()-tf:.1f}s)", flush=True)

    # Evaluate standalone Full-Dim MLP
    nst_tr_preds, nst_va_preds, cutoffs = [], [], []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_oof[tr_idx], p2_oof[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID)
        cutoffs.append([float(t1_k), float(t2_k)])
        nst_tr_preds.append(predict_ordinal_cutoffs(fold_tr_p1[k], fold_tr_p2[k], t1_k, t2_k))
        nst_va_preds.append(predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k))

    res_mlp = evaluate_cv_predictions(y_3class, folds, fold_tr_true, nst_tr_preds, nst_va_preds)
    ll1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
    ll2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
    br1 = float(brier_score_loss(y1_all, p1_oof))
    br2 = float(brier_score_loss(y2_all, p2_oof))

    exp_mlp = "v2_pathA_qwen3_fullmlp"
    print(
        f"\n[{exp_mlp}] TrF1={res_mlp['train_macro_f1']:.4f} | VaF1={res_mlp['val_macro_f1']:.4f}±{res_mlp['val_macro_f1_std']:.4f} | "
        f"MedF1={res_mlp['medium_f1']:.4f} | Gap={res_mlp['train_val_gap']:.4f} | QWK={res_mlp['qwk']:.4f} | "
        f"Sev={res_mlp['severe_err_rate']*100:.2f}% | VaAcc={res_mlp['val_accuracy']:.4f} | "
        f"LL=({ll1:.4f},{ll2:.4f}) [mean {0.5*(ll1+ll2):.4f}] | Brier={0.5*(br1+br2):.4f}",
        flush=True,
    )

    cumul_mlp = np.column_stack([p1_oof, p2_oof]).astype(np.float32)
    probs3_mlp = combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32)

    save_d = {"cumul_oof": cumul_mlp}
    for k in range(N_SPLITS):
        save_d[f"tr_p1_f{k}"] = fold_tr_p1[k].astype(np.float32)
        save_d[f"tr_p2_f{k}"] = fold_tr_p2[k].astype(np.float32)
    np.savez(V2_OOF_DIR / "v2_pathA_qwen3_fullmlp_fold_probs.npz", **save_d)

    # Evaluate Nested-CV Platt Simplex blends with cached Path A SVM (c005 & c008) & LGB
    svm_c008 = np.load(V2_OOF_DIR / "v2_pathA_qwen3_svm_c008_cumul_oof.npy").astype(np.float64)
    svm_c005 = np.load(V2_OOF_DIR / "v2_pathA_qwen3_svm_c005_cumul_oof.npy").astype(np.float64)
    lgb_q = np.load(V2_OOF_DIR / "v2_pathA_qwen3_lgb_cumul_oof.npy").astype(np.float64)
    pca_mlp = np.load(V2_OOF_DIR / "v2_pathA_qwen3_mlp_cumul_oof.npy").astype(np.float64)

    print("\n=== Strict 2-Level Nested-CV Platt Simplex Blends with Full-Dim MLP ===")
    blends = {
        "v2_pathA_fullmlp_svm008_simplex": {"full_mlp": cumul_mlp.astype(np.float64), "svm_c008": svm_c008, "lgb": lgb_q},
        "v2_pathA_fullmlp_svm005_simplex": {"full_mlp": cumul_mlp.astype(np.float64), "svm_c005": svm_c005, "lgb": lgb_q},
        "v2_pathA_fullmlp_pcamlp_svm008": {"full_mlp": cumul_mlp.astype(np.float64), "pca_mlp": pca_mlp, "svm_c008": svm_c008, "lgb": lgb_q},
    }
    blend_results = {}
    for bname, boofs in blends.items():
        br = eval_nested_simplex(boofs, y_3class, folds, outer_splits)
        blend_results[bname] = br
        print(
            f"  [{bname:32s}] VaF1={br['val_macro_f1']:.4f}±{br['val_macro_f1_std']:.4f} | "
            f"VaAcc={br['val_accuracy']:.4f} | MedF1={br['medium_f1']:.4f} | QWK={br['qwk']:.4f} | "
            f"Sev={br['severe_err_rate']*100:.2f}% | LL={br['ll_mean']:.5f} | Brier={br['brier_mean']:.5f}"
        )
        print(f"      w1={br['mean_w1']} | w2={br['mean_w2']} | cutoffs={br['median_cutoffs']}")

    best_bname = max(blend_results, key=lambda n: (round(blend_results[n]["val_macro_f1"], 5), -blend_results[n]["ll_mean"]))
    best_br = blend_results[best_bname]

    # Log Full-Dim MLP and best Simplex Blend to v2_experiment_tracker.csv
    tracker_df = pd.read_csv(V2_TRACKER_CSV)
    drop_ids = {exp_mlp, "v2_pathA_qwen3_fullmlp_simplex"}
    if tracker_df["exp_id"].isin(drop_ids).any():
        tracker_df[~tracker_df["exp_id"].isin(drop_ids)].to_csv(V2_TRACKER_CSV, index=False)

    log_v2_experiment(
        exp_id=exp_mlp,
        branch="mlp",
        change_summary=(
            f"v2 Path A Option 1 Full-Dim 1896-d MLP (1024 Qwen3 + 768 BGE + 64 SVD + 40 dom, no PCA, "
            f"in_drop=0.30, 256->64->2, drop=0.50/0.45, wd=3e-2, ls=0.05, 3-seed avg, 15% inner ES, LL=({ll1:.4f},{ll2:.4f}))"
        ),
        train_macro_f1=res_mlp["train_macro_f1"],
        val_macro_f1=res_mlp["val_macro_f1"],
        val_macro_f1_std=res_mlp["val_macro_f1_std"],
        medium_f1=res_mlp["medium_f1"],
        qwk=res_mlp["qwk"],
        severe_err_rate=res_mlp["severe_err_rate"],
        oof_probs=probs3_mlp,
        decision="keep",
        expected_len=EXPECTED_TRAIN_ROWS,
        extra_oof_arrays={"cumul": cumul_mlp},
    )

    log_v2_experiment(
        exp_id="v2_pathA_qwen3_fullmlp_simplex",
        branch="ensemble",
        change_summary=(
            f"v2 Path A Option 1 Nested-CV Platt Simplex ({best_bname}; w1={best_br['mean_w1']}, "
            f"w2={best_br['mean_w2']}, cutoffs={best_br['median_cutoffs']}, LL={best_br['ll_mean']:.4f}, taco_test untouched)"
        ),
        train_macro_f1=best_br["train_macro_f1"],
        val_macro_f1=best_br["val_macro_f1"],
        val_macro_f1_std=best_br["val_macro_f1_std"],
        medium_f1=best_br["medium_f1"],
        qwk=best_br["qwk"],
        severe_err_rate=best_br["severe_err_rate"],
        oof_probs=best_br["probs_3c"],
        decision="keep",
        expected_len=EXPECTED_TRAIN_ROWS,
        extra_oof_arrays={"cumul": best_br["cumul_oof"]},
    )

    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"\nDone in {time.perf_counter()-t0:.1f}s | Best blend: {best_bname} (VaF1={best_br['val_macro_f1']:.4f})")


if __name__ == "__main__":
    main()
