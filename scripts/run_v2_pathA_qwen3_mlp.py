"""Path A (Pure 3-Class) — Low-Variance Label-Smoothed Tabular MLP with [BGE + Qwen3-0.6B].

Runs in its own PyTorch-only process (isolated from LightGBM to avoid macOS dual-libomp collisions).
Uses natural-variance PCA(BGE, 96) + PCA(Qwen3, 128) + SVD(clean_tfidf, 64) + scaled 40 domain features,
strictly fit in-fold on locked v2 folds. NEVER touches taco_test.csv.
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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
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
QWEN_META_PATH = ARTIFACTS_DIR / "train_qwen3_emb_06b_meta.json"
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)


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


class LowVarOrdinalMLP(nn.Module):
    def __init__(self, input_dim: int, in_drop: float = 0.15, dropout: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(input_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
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


def main() -> None:
    t0 = time.perf_counter()
    if not QWEN_EMB_PATH.exists():
        raise FileNotFoundError(
            f"Missing {QWEN_EMB_PATH}. Run notebooks/16_colab_extract_qwen3_embeddings.ipynb on Colab T4 "
            "and place train_qwen3_emb_06b.npy in task-prediction/artifacts/ first."
        )

    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS and feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    # Verify Qwen3 embeddings alignment & quality
    X_qwen = np.load(QWEN_EMB_PATH).astype(np.float32)
    assert X_qwen.shape[0] == EXPECTED_TRAIN_ROWS and X_qwen.ndim == 2 and np.isfinite(X_qwen).all()
    if QWEN_META_PATH.exists():
        qmeta = json.loads(QWEN_META_PATH.read_text(encoding="utf-8"))
        pid_sha = hashlib.sha256("\n".join(cached_df["problem_id"].astype(str)).encode("utf-8")).hexdigest()
        assert qmeta.get("problem_id_sha256") == pid_sha, "Qwen3 embeddings problem_id SHA-256 mismatch!"
    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)

    dom_40_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_40_df.columns)
    dom_prep = dom_40_df.copy()
    for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
        dom_prep[c] = np.log1p(np.maximum(dom_prep[c].to_numpy(dtype=np.float64), 0.0))
    X_dom_all = dom_prep.to_numpy(dtype=np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    label_smooth = 0.05

    print(f"=== Path A (3-Class) Low-Var MLP: Qwen3 {X_qwen.shape} + BGE {X_bge.shape} (device={device}) ===", flush=True)
    p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    fold_tr_p1, fold_tr_p2, fold_tr_true, best_epochs = [], [], [], []

    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        tf = time.perf_counter()
        y_tr_all = y_3class[tr_idx]
        idx_loc = np.arange(len(y_tr_all))
        fit_loc, es_loc = train_test_split(idx_loc, test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k)

        # Natural-variance PCA on BGE (96) + Qwen3 (128) + SVD(clean_tfidf, 64)
        pca_b = PCA(n_components=96, random_state=RANDOM_SEED)
        Xb_tr = pca_b.fit_transform(X_bge[tr_idx]).astype(np.float32)
        Xb_va = pca_b.transform(X_bge[va_idx]).astype(np.float32)

        pca_q = PCA(n_components=128, random_state=RANDOM_SEED)
        Xq_tr = pca_q.fit_transform(X_qwen[tr_idx]).astype(np.float32)
        Xq_va = pca_q.transform(X_qwen[va_idx]).astype(np.float32)

        tf_ct = build_clean_tfidf_ct()
        Xtf_tr = tf_ct.fit_transform(cached_df.iloc[tr_idx])
        Xtf_va = tf_ct.transform(cached_df.iloc[va_idx])
        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        Xs_tr = svd.fit_transform(Xtf_tr).astype(np.float32)
        Xs_va = svd.transform(Xtf_va).astype(np.float32)

        # Scale ONLY domain block strictly on fit_loc; keep PCA/SVD on natural variance scale (scaled by block std)
        imp = SimpleImputer(strategy="median")
        D_tr_raw = imp.fit_transform(X_dom_all[tr_idx]).astype(np.float32)
        D_va_raw = imp.transform(X_dom_all[va_idx]).astype(np.float32)
        sc_dom = StandardScaler()
        D_tr = np.zeros_like(D_tr_raw)
        D_tr[fit_loc] = sc_dom.fit_transform(D_tr_raw[fit_loc]).astype(np.float32)
        D_tr[es_loc] = sc_dom.transform(D_tr_raw[es_loc]).astype(np.float32)
        D_va = sc_dom.transform(D_va_raw).astype(np.float32)

        # Normalize global block RMS so BGE/Qwen3/SVD/Domain sit on comparable scale without inflating noisy trailing PCs
        def scale_block(tr_b: np.ndarray, va_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rms = float(np.sqrt(np.mean(tr_b[fit_loc] ** 2))) + 1e-6
            return (tr_b / rms).astype(np.float32), (va_b / rms).astype(np.float32)

        Xb_tr, Xb_va = scale_block(Xb_tr, Xb_va)
        Xq_tr, Xq_va = scale_block(Xq_tr, Xq_va)
        Xs_tr, Xs_va = scale_block(Xs_tr, Xs_va)

        X_tr_all = np.hstack([Xq_tr, Xb_tr, Xs_tr, D_tr]).astype(np.float32)
        X_va = np.hstack([Xq_va, Xb_va, Xs_va, D_va]).astype(np.float32)
        X_fit, X_es = X_tr_all[fit_loc], X_tr_all[es_loc]
        y_fit, y_es = y_tr_all[fit_loc], y_tr_all[es_loc]

        y1_fit, y2_fit = make_ordinal_targets(y_fit)
        y1_es, y2_es = make_ordinal_targets(y_es)
        Y_fit_sm = np.column_stack([y1_fit, y2_fit]).astype(np.float32) * (1.0 - label_smooth) + 0.5 * label_smooth
        Y_es_raw = np.column_stack([y1_es, y2_es]).astype(np.float32)

        set_all_seeds(RANDOM_SEED + k)
        gen = torch.Generator().manual_seed(RANDOM_SEED + k)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit_sm)),
            batch_size=256,
            shuffle=True,
            generator=gen,
        )
        model = LowVarOrdinalMLP(input_dim=X_fit.shape[1], in_drop=0.15, dropout=0.45).to(device)
        crit = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

        X_es_t = torch.from_numpy(X_es).to(device=device, dtype=torch.float32)
        Y_es_t = torch.from_numpy(Y_es_raw).to(device=device, dtype=torch.float32)

        best_loss, best_ep, no_imp = float("inf"), 0, 0
        best_state = copy.deepcopy(model.state_dict())
        for ep in range(1, 81):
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
                if no_imp >= 10:
                    break

        model.load_state_dict(best_state)
        best_epochs.append(best_ep)
        pr_tr = predict_proba(model, X_tr_all, device=device)
        pr_va = predict_proba(model, X_va, device=device)
        p1_tr, p2_tr = enforce_ordinal_monotonicity(pr_tr[:, 0], pr_tr[:, 1])
        p1_va, p2_va = enforce_ordinal_monotonicity(pr_va[:, 0], pr_va[:, 1])

        p1_oof[va_idx], p2_oof[va_idx] = p1_va, p2_va
        fold_tr_p1.append(p1_tr)
        fold_tr_p2.append(p2_tr)
        fold_tr_true.append(y_tr_all)
        print(f"  Fold {k}: best_ep={best_ep} es_loss={best_loss:.4f} ({time.perf_counter()-tf:.1f}s)", flush=True)

    nst_tr_preds, nst_va_preds = [], []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(p1_oof[tr_idx], p2_oof[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID)
        nst_tr_preds.append(predict_ordinal_cutoffs(fold_tr_p1[k], fold_tr_p2[k], t1_k, t2_k))
        nst_va_preds.append(predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k))

    res = evaluate_cv_predictions(y_3class, folds, fold_tr_true, nst_tr_preds, nst_va_preds)
    ll1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
    ll2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
    exp_id = "v2_pathA_qwen3_mlp"
    print(
        f"\n[{exp_id}] TrF1={res['train_macro_f1']:.4f} | VaF1={res['val_macro_f1']:.4f}±{res['val_macro_f1_std']:.4f} | "
        f"MedF1={res['medium_f1']:.4f} | Gap={res['train_val_gap']:.4f} | QWK={res['qwk']:.4f} | "
        f"Sev={res['severe_err_rate']*100:.2f}% | VaAcc={res['val_accuracy']:.4f} | LL=({ll1:.4f},{ll2:.4f})",
        flush=True,
    )

    cumul_oof = np.column_stack([p1_oof, p2_oof]).astype(np.float32)
    probs_3c = combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32)

    tracker_df = pd.read_csv(V2_TRACKER_CSV)
    if (tracker_df["exp_id"] == exp_id).any():
        tracker_df[tracker_df["exp_id"] != exp_id].to_csv(V2_TRACKER_CSV, index=False)
    log_v2_experiment(
        exp_id=exp_id,
        branch="mlp",
        change_summary=(
            f"v2 Path A 3-Class Low-Var MLP (Qwen3-0.6B PCA128 + BGE PCA96 + SVD64 + 40 domain, "
            f"in_drop=0.15, drop=0.45, wd=2e-2, ls=0.05, 15% inner ES [ep={best_epochs}], LL=({ll1:.4f},{ll2:.4f}))"
        ),
        train_macro_f1=res["train_macro_f1"],
        val_macro_f1=res["val_macro_f1"],
        val_macro_f1_std=res["val_macro_f1_std"],
        medium_f1=res["medium_f1"],
        qwk=res["qwk"],
        severe_err_rate=res["severe_err_rate"],
        oof_probs=probs_3c,
        decision="keep",
        expected_len=EXPECTED_TRAIN_ROWS,
        extra_oof_arrays={"cumul": cumul_oof},
    )

    save_d = {"cumul_oof": cumul_oof}
    for k in range(N_SPLITS):
        save_d[f"tr_p1_f{k}"] = fold_tr_p1[k].astype(np.float32)
        save_d[f"tr_p2_f{k}"] = fold_tr_p2[k].astype(np.float32)
    np.savez(V2_OOF_DIR / "v2_pathA_qwen3_mlp_fold_probs.npz", **save_d)
    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"Saved v2_pathA_qwen3_mlp_fold_probs.npz in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
