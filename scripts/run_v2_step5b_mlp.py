"""Step 5B — Branch D: Regularized 2-Threshold Ordinal Tabular MLP (v2_step5_mlp).

Features: in-fold StandardScaler([PCA(BGE, 128), SVD(clean_tfidf, 64), Domain])
(with log1p on heavy-tailed non-negative domain counts/densities before StandardScaler).
Model: PyTorch 2-layer MLP (input_dim -> 128 -> 64 -> 2) with Dropout(0.4-0.5),
weight_decay, BCEWithLogitsLoss, MPS with CPU fallback, fixed random seeds, and
early stopping strictly on an internal 15% validation split carved from the training fold.
Never touches, loads, or evaluates on taco_test.csv.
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

T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)

MLP_CONFIGS = [
    {
        "exp_id": "v2_step5_mlp_d04_wd1e2",
        "dropout": 0.40,
        "weight_decay": 1e-2,
        "lr": 1e-3,
        "batch_size": 256,
        "max_epochs": 60,
        "patience": 8,
    },
    {
        "exp_id": "v2_step5_mlp_d05_wd1e2",
        "dropout": 0.50,
        "weight_decay": 1e-2,
        "lr": 1e-3,
        "batch_size": 256,
        "max_epochs": 60,
        "patience": 8,
    },
    {
        "exp_id": "v2_step5_mlp_d05_wd3e2",
        "dropout": 0.50,
        "weight_decay": 3e-2,
        "lr": 1e-3,
        "batch_size": 256,
        "max_epochs": 60,
        "patience": 8,
    },
]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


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


class OrdinalTabularMLP(nn.Module):
    """Regularized 2-hidden-layer tabular MLP: input_dim -> 128 -> 64 -> 2."""

    def __init__(self, input_dim: int, dropout: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict_proba_mlp(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    probs_list = []
    n = len(X)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_list.append(probs)
    return np.vstack(probs_list).astype(np.float64)


def train_one_fold_mlp(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    cfg: dict,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, int, float]:
    set_all_seeds(seed)
    y1_fit, y2_fit = make_ordinal_targets(y_fit)
    y1_es, y2_es = make_ordinal_targets(y_es)

    Y_fit = np.column_stack([y1_fit, y2_fit]).astype(np.float32)
    Y_es = np.column_stack([y1_es, y2_es]).astype(np.float32)

    ds_fit = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit))
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader_fit = DataLoader(ds_fit, batch_size=int(cfg["batch_size"]), shuffle=True, generator=gen)

    X_es_t = torch.from_numpy(X_es).to(device=device, dtype=torch.float32)
    Y_es_t = torch.from_numpy(Y_es).to(device=device, dtype=torch.float32)

    model = OrdinalTabularMLP(input_dim=X_fit.shape[1], dropout=float(cfg["dropout"])).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    patience = int(cfg["patience"])

    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        for xb, yb in loader_fit:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            es_logits = model(X_es_t)
            es_loss = float(criterion(es_logits, Y_es_t).item())

        scheduler.step(es_loss)

        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_loss


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    device = get_device()
    torch.set_num_threads(min(8, torch.get_num_threads()))

    # Read Step 5A decision
    audit_path = V2_OOF_DIR / "v2_step5a_interactions_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"Run Step 5A first; missing {audit_path}")
    step5a_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    use_interactions = bool(step5a_audit["keep_interactions_for_step5b"])
    active_domain_cols = list(step5a_audit["active_domain_columns"])

    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    assert feat_cols == V2_DOMAIN_FEATURES

    if use_interactions:
        dom_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
        assert list(dom_df.columns) == active_domain_cols
    else:
        dom_df = cached_df[V2_DOMAIN_FEATURES].astype(np.float64).copy()
        assert list(dom_df.columns) == active_domain_cols

    # Apply deterministic elementwise log1p to heavy-tailed non-negative count/density columns
    # so StandardScaler does not produce ~99-sigma outliers in the MLP input layer.
    dom_prepared = dom_df[active_domain_cols].copy()
    log1p_applied = [c for c in active_domain_cols if c in V2_ALL_LOG1P_FEATURES]
    for c in log1p_applied:
        dom_prepared[c] = np.log1p(np.maximum(dom_prepared[c].to_numpy(dtype=np.float64), 0.0))
    X_dom_all = dom_prepared.to_numpy(dtype=np.float32)
    assert np.isfinite(X_dom_all).all()

    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    assert X_bge.shape == (EXPECTED_TRAIN_ROWS, 768) and np.isfinite(X_bge).all()

    print("=== Step 5B — Branch D: Regularized 2-Threshold Ordinal Tabular MLP ===")
    print(f"Device                     : {device} (MPS available={torch.backends.mps.is_available()})")
    print(f"Using Step 5A interactions : {use_interactions} ({len(active_domain_cols)} domain features)")
    print(f"Configs to sweep           : {[c['exp_id'] for c in MLP_CONFIGS]}")

    # 1. Build in-fold StandardScaler([PCA(BGE, 128), SVD(clean_tfidf, 64), Domain]) ONCE per fold
    # Carve stratified 15% internal ES split strictly from tr_idx; fit StandardScaler strictly on fit_loc
    # (and PCA + SVD strictly on tr_idx, never touching va_idx).
    fold_cache = []
    t_feat = time.perf_counter()
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t_f = time.perf_counter()
        y_tr_all = y_3class[tr_idx]
        y_va = y_3class[va_idx]

        idx_loc = np.arange(len(y_tr_all))
        fit_loc, es_loc = train_test_split(
            idx_loc, test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k
        )

        # Fit PCA(128) strictly on outer training fold (or inner fit_loc for zero inner-ES leakage too)
        pca = PCA(n_components=128, random_state=RANDOM_SEED)
        X_pca_tr = pca.fit_transform(X_bge[tr_idx]).astype(np.float32)
        X_pca_va = pca.transform(X_bge[va_idx]).astype(np.float32)

        # Fit TF-IDF + TruncatedSVD(64) strictly on outer training fold
        tfidf_ct = build_clean_tfidf_ct()
        X_tf_tr = tfidf_ct.fit_transform(cached_df.iloc[tr_idx])
        X_tf_va = tfidf_ct.transform(cached_df.iloc[va_idx])

        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        X_svd_tr = svd.fit_transform(X_tf_tr).astype(np.float32)
        X_svd_va = svd.transform(X_tf_va).astype(np.float32)

        # Impute domain strictly on outer training fold
        imp = SimpleImputer(strategy="median")
        X_dom_tr = imp.fit_transform(X_dom_all[tr_idx]).astype(np.float32)
        X_dom_va = imp.transform(X_dom_all[va_idx]).astype(np.float32)

        # Concatenate [PCA(BGE, 128), SVD(clean_tfidf, 64), Domain]
        X_tr_raw = np.hstack([X_pca_tr, X_svd_tr, X_dom_tr]).astype(np.float32)
        X_va_raw = np.hstack([X_pca_va, X_svd_va, X_dom_va]).astype(np.float32)

        # Fit StandardScaler strictly on inner training subset (fit_loc) -> zero leakage to es_loc or va_idx
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_tr_raw[fit_loc]).astype(np.float32)
        X_es = scaler.transform(X_tr_raw[es_loc]).astype(np.float32)
        X_va = scaler.transform(X_va_raw).astype(np.float32)

        assert np.isfinite(X_fit).all() and np.isfinite(X_es).all() and np.isfinite(X_va).all()

        fold_cache.append(
            {
                "fold": k,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "X_fit": X_fit,
                "y_fit": y_tr_all[fit_loc],
                "X_es": X_es,
                "y_es": y_tr_all[es_loc],
                "X_va": X_va,
                "y_va": y_va,
            }
        )
        print(
            f"  Fold {k} ({time.perf_counter() - t_f:.1f}s) | "
            f"X_fit={X_fit.shape}, X_es={X_es.shape}, X_va={X_va.shape}, max|z|={np.max(np.abs(X_fit)):.2f}"
        )

    input_dim = fold_cache[0]["X_fit"].shape[1]
    print(f"All 5 dense scaled fold matrices (dim={input_dim}) built in {time.perf_counter() - t_feat:.1f}s.\n")

    # 2. Sweep regularization configs
    y1_all, y2_all = make_ordinal_targets(y_3class)
    sweep_records = []
    sweep_artifacts = {}

    for cfg in MLP_CONFIGS:
        t_run = time.perf_counter()
        exp_id = cfg["exp_id"]

        p1_oof_raw = np.empty(len(y_3class), dtype=np.float64)
        p2_oof_raw = np.empty(len(y_3class), dtype=np.float64)
        p1_oof = np.empty(len(y_3class), dtype=np.float64)
        p2_oof = np.empty(len(y_3class), dtype=np.float64)

        tr_true_list = []
        tr_probas_list = []
        best_epochs = []
        best_es_losses = []

        for k, fm in enumerate(fold_cache):
            va_idx = fm["va_idx"]
            model, best_ep, best_es_loss = train_one_fold_mlp(
                fm["X_fit"],
                fm["y_fit"],
                fm["X_es"],
                fm["y_es"],
                cfg=cfg,
                seed=RANDOM_SEED + k,
                device=device,
            )
            best_epochs.append(best_ep)
            best_es_losses.append(best_es_loss)

            probs_fit = predict_proba_mlp(model, fm["X_fit"], device=device)
            probs_va = predict_proba_mlp(model, fm["X_va"], device=device)

            p1_oof_raw[va_idx] = probs_va[:, 0]
            p2_oof_raw[va_idx] = probs_va[:, 1]

            # Enforce monotonicity (p2 <= p1)
            p1_va, p2_va = enforce_ordinal_monotonicity(probs_va[:, 0], probs_va[:, 1])
            p1_tr, p2_tr = enforce_ordinal_monotonicity(probs_fit[:, 0], probs_fit[:, 1])

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va
            tr_true_list.append(fm["y_fit"])
            tr_probas_list.append((p1_tr, p2_tr))

        assert np.all(p2_oof <= p1_oof + 1e-12), "Monotonicity violation after enforcement!"
        mono_viol_raw_rate = float(np.mean(p2_oof_raw > p1_oof_raw))
        mono_viol_raw_cnt = int(np.sum(p2_oof_raw > p1_oof_raw))
        mono_viol_post_cnt = int(np.sum(p2_oof > p1_oof))

        probs_3c_oof = combine_ordinal_probas(p1_oof, p2_oof)

        ll_p1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
        ll_p2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
        br_p1 = float(brier_score_loss(y1_all, p1_oof))
        br_p2 = float(brier_score_loss(y2_all, p2_oof))

        # Default (0.50, 0.50)
        def_tr_preds, def_va_preds, def_tr_accs, def_va_accs = [], [], [], []
        for k, fm in enumerate(fold_cache):
            p1_tr, p2_tr = tr_probas_list[k]
            va_idx = fm["va_idx"]
            tr_p = predict_ordinal_cutoffs(p1_tr, p2_tr, 0.50, 0.50)
            va_p = predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], 0.50, 0.50)
            def_tr_preds.append(tr_p)
            def_va_preds.append(va_p)
            def_tr_accs.append(float(np.mean(tr_p == fm["y_fit"])))
            def_va_accs.append(float(np.mean(va_p == fm["y_va"])))
        res_def = evaluate_cv_predictions(y_3class, folds, tr_true_list, def_tr_preds, def_va_preds)

        # Nested-CV tuned (t1, t2) strictly on folds != k
        nst_tr_preds, nst_va_preds, nst_tr_accs, nst_va_accs, cutoffs = [], [], [], [], []
        for k, fm in enumerate(fold_cache):
            va_idx = fm["va_idx"]
            mask_other = np.ones(len(y_3class), dtype=bool)
            mask_other[va_idx] = False
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
                p1_oof[mask_other], p2_oof[mask_other], y_3class[mask_other], T1_GRID, T2_GRID
            )
            p1_tr, p2_tr = tr_probas_list[k]
            tr_p = predict_ordinal_cutoffs(p1_tr, p2_tr, t1_k, t2_k)
            va_p = predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k)
            nst_tr_preds.append(tr_p)
            nst_va_preds.append(va_p)
            nst_tr_accs.append(float(np.mean(tr_p == fm["y_fit"])))
            nst_va_accs.append(float(np.mean(va_p == fm["y_va"])))
            cutoffs.append([float(t1_k), float(t2_k)])
        res_nst = evaluate_cv_predictions(y_3class, folds, tr_true_list, nst_tr_preds, nst_va_preds)

        rec = {
            "exp_id": exp_id,
            "dropout": float(cfg["dropout"]),
            "weight_decay": float(cfg["weight_decay"]),
            "best_epochs": best_epochs,
            "best_epoch_mean": float(np.mean(best_epochs)),
            "best_es_loss_mean": float(np.mean(best_es_losses)),
            "runtime_s": round(time.perf_counter() - t_run, 1),
            "train_macro_f1": res_nst["train_macro_f1"],
            "val_macro_f1": res_nst["val_macro_f1"],
            "val_macro_f1_std": res_nst["val_macro_f1_std"],
            "medium_f1": res_nst["medium_f1"],
            "train_val_gap": res_nst["train_val_gap"],
            "qwk": res_nst["qwk"],
            "severe_err_rate": res_nst["severe_err_rate"],
            "train_acc": float(np.mean(nst_tr_accs)),
            "train_acc_std": float(np.std(nst_tr_accs, ddof=1)),
            "val_acc": float(np.mean(nst_va_accs)),
            "val_acc_std": float(np.std(nst_va_accs, ddof=1)),
            "oof_acc": float(res_nst["oof_metrics"]["accuracy"]),
            "acc_gap": float(np.mean(nst_tr_accs) - np.mean(nst_va_accs)),
            "cutoffs": cutoffs,
            "per_fold": res_nst["per_fold"],
            "def_train_macro_f1": res_def["train_macro_f1"],
            "def_val_macro_f1": res_def["val_macro_f1"],
            "def_val_macro_f1_std": res_def["val_macro_f1_std"],
            "def_medium_f1": res_def["medium_f1"],
            "def_train_val_gap": res_def["train_val_gap"],
            "def_qwk": res_def["qwk"],
            "def_severe_err_rate": res_def["severe_err_rate"],
            "def_train_acc": float(np.mean(def_tr_accs)),
            "def_val_acc": float(np.mean(def_va_accs)),
            "log_loss_p1": ll_p1,
            "log_loss_p2": ll_p2,
            "brier_p1": br_p1,
            "brier_p2": br_p2,
            "mono_viol_raw_rate": mono_viol_raw_rate,
            "mono_viol_raw_count": mono_viol_raw_cnt,
            "mono_viol_post_count": mono_viol_post_cnt,
        }
        sweep_records.append(rec)
        sweep_artifacts[exp_id] = {
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": probs_3c_oof.astype(np.float32),
        }
        print(
            f"[{exp_id:24s}] ({rec['runtime_s']:4.1f}s, ep={rec['best_epoch_mean']:.1f}) | "
            f"TrF1={rec['train_macro_f1']:.4f} VaF1={rec['val_macro_f1']:.4f}±{rec['val_macro_f1_std']:.4f} "
            f"Med={rec['medium_f1']:.4f} Gap={rec['train_val_gap']:.4f} QWK={rec['qwk']:.4f} "
            f"Sev={rec['severe_err_rate']*100:.2f}% TrAcc={rec['train_acc']:.4f} VaAcc={rec['val_acc']:.4f} | "
            f"Def0.50={rec['def_val_macro_f1']:.4f} LL=({ll_p1:.4f},{ll_p2:.4f}) "
            f"RawMonoViol={mono_viol_raw_rate*100:.2f}% -> Post={mono_viol_post_cnt}",
            flush=True,
        )

    # 3. Winner selection (top Val Macro F1; within ±0.001 prefer smaller Train-Val gap, tie-break Medium F1)
    best_val_f1 = max(r["val_macro_f1"] for r in sweep_records)
    candidates = [r for r in sweep_records if (best_val_f1 - r["val_macro_f1"]) <= 0.001]
    candidates.sort(key=lambda r: (r["train_val_gap"], -r["medium_f1"], -r["val_macro_f1"]))
    winner = candidates[0]
    winner_id = winner["exp_id"]
    print(
        f"\n>>> Selected Branch D (MLP) Winner: {winner_id} "
        f"(dropout={winner['dropout']}, wd={winner['weight_decay']})"
    )

    # 4. Log all sweep runs to v2_experiment_tracker.csv (avoiding duplicate v2_step5_mlp_* rows)
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    mlp_ids = {r["exp_id"] for r in sweep_records}
    if tracker_before["exp_id"].isin(mlp_ids).any():
        tracker_before[~tracker_before["exp_id"].isin(mlp_ids)].to_csv(V2_TRACKER_CSV, index=False)

    dom_label = f"{len(active_domain_cols)} domain" + (" (+6 interactions)" if use_interactions else "")
    for r in sweep_records:
        eid = r["exp_id"]
        dec = "keep" if eid == winner_id else "revert"
        r["decision"] = dec
        summary = (
            f"v2 Step 5B Branch D Regularized 2-Threshold Ordinal Tabular MLP "
            f"(in-fold StandardScaler([PCA128, SVD64, {dom_label}]), {input_dim}->128->64->2, "
            f"LayerNorm+SiLU, Dropout={r['dropout']:.2f}, AdamW wd={r['weight_decay']:.0e}, "
            f"15% inner ES [mean ep={r['best_epoch_mean']:.1f}], mono-enforced, nested-CV cutoffs; "
            f"Def0.50 F1={r['def_val_macro_f1']:.4f}, RawMonoViol={r['mono_viol_raw_rate']*100:.2f}%)"
        )
        art = sweep_artifacts[eid]
        log_v2_experiment(
            exp_id=eid,
            branch="mlp",
            change_summary=summary,
            train_macro_f1=r["train_macro_f1"],
            val_macro_f1=r["val_macro_f1"],
            val_macro_f1_std=r["val_macro_f1_std"],
            medium_f1=r["medium_f1"],
            qwk=r["qwk"],
            severe_err_rate=r["severe_err_rate"],
            oof_probs=art["probs_3c_oof"],
            decision=dec,
            expected_len=len(y_3class),
            extra_oof_arrays={"cumul": art["cumul_oof"]},
        )

    # 5. Save best (23189, 2) OOF array and best config JSON
    win_cumul = sweep_artifacts[winner_id]["cumul_oof"]
    assert win_cumul.shape == (EXPECTED_TRAIN_ROWS, 2)
    assert win_cumul.dtype == np.float32
    assert np.isfinite(win_cumul).all()
    assert np.all(win_cumul[:, 1] <= win_cumul[:, 0] + 1e-7)

    best_oof_path = V2_OOF_DIR / "v2_step5_mlp_best_oof.npy"
    np.save(best_oof_path, win_cumul)

    best_cfg = {
        "exp_id": winner_id,
        "branch": "mlp",
        "model_type": "Regularized 2-threshold ordinal PyTorch Tabular MLP (input_dim->128->64->2)",
        "oof_path": "results/v2_oof/v2_step5_mlp_best_oof.npy",
        "oof_shape": list(win_cumul.shape),
        "oof_columns": ["p1_P_y_ge_1", "p2_P_y_ge_2"],
        "oof_dtype": "float32",
        "oof_3class_path": f"results/v2_oof/{winner_id}_oof.npy",
        "used_step5a_interactions": use_interactions,
        "input_dim": input_dim,
        "domain_feature_count": len(active_domain_cols),
        "domain_feature_columns": active_domain_cols,
        "log1p_domain_columns": log1p_applied,
        "hyperparameters": {
            "architecture": f"{input_dim}->128->64->2 (LayerNorm+SiLU+Dropout)",
            "dropout": winner["dropout"],
            "weight_decay": winner["weight_decay"],
            "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW (lr=1e-3, ReduceLROnPlateau factor=0.5 patience=3)",
            "batch_size": 256,
            "max_epochs": 60,
            "early_stopping_patience": 8,
            "inner_es_val_fraction": 0.15,
            "best_epochs_per_fold": winner["best_epochs"],
            "device": str(device),
            "monotonicity_enforced": "isotonic_midpoint_p2_le_p1",
            "random_state": RANDOM_SEED,
        },
        "cv_protocol": {
            "folds_path": "artifacts/v2_cv_folds.npy",
            "folds_sha256": folds_sha_before,
            "n_splits": N_SPLITS,
            "n_train_rows": EXPECTED_TRAIN_ROWS,
            "held_out_test_touched": False,
        },
        "nested_cv_cutoffs_per_fold": winner["cutoffs"],
        "median_cutoffs": [
            float(np.median([c[0] for c in winner["cutoffs"]])),
            float(np.median([c[1] for c in winner["cutoffs"]])),
        ],
        "metrics_nested_cv": {
            "train_macro_f1": round(winner["train_macro_f1"], 6),
            "val_macro_f1": round(winner["val_macro_f1"], 6),
            "val_macro_f1_std": round(winner["val_macro_f1_std"], 6),
            "medium_f1": round(winner["medium_f1"], 6),
            "train_val_gap": round(winner["train_val_gap"], 6),
            "qwk": round(winner["qwk"], 6),
            "severe_err_rate": round(winner["severe_err_rate"], 6),
            "train_accuracy": round(winner["train_acc"], 6),
            "val_accuracy": round(winner["val_acc"], 6),
            "val_accuracy_std": round(winner["val_acc_std"], 6),
            "oof_accuracy": round(winner["oof_acc"], 6),
            "accuracy_gap": round(winner["acc_gap"], 6),
        },
        "metrics_default_050_050": {
            "train_macro_f1": round(winner["def_train_macro_f1"], 6),
            "val_macro_f1": round(winner["def_val_macro_f1"], 6),
            "val_macro_f1_std": round(winner["def_val_macro_f1_std"], 6),
            "medium_f1": round(winner["def_medium_f1"], 6),
            "train_val_gap": round(winner["def_train_val_gap"], 6),
            "qwk": round(winner["def_qwk"], 6),
            "severe_err_rate": round(winner["def_severe_err_rate"], 6),
            "train_accuracy": round(winner["def_train_acc"], 6),
            "val_accuracy": round(winner["def_val_acc"], 6),
        },
        "ordinal_probability_diagnostics": {
            "log_loss_p1": round(winner["log_loss_p1"], 6),
            "log_loss_p2": round(winner["log_loss_p2"], 6),
            "brier_p1": round(winner["brier_p1"], 6),
            "brier_p2": round(winner["brier_p2"], 6),
            "raw_monotonicity_violation_rate": round(winner["mono_viol_raw_rate"], 6),
            "raw_monotonicity_violation_count": winner["mono_viol_raw_count"],
            "post_monotonicity_violation_count": winner["mono_viol_post_count"],
        },
        "sweep_summary": [
            {
                "exp_id": r["exp_id"],
                "dropout": r["dropout"],
                "weight_decay": r["weight_decay"],
                "best_epoch_mean": round(r["best_epoch_mean"], 2),
                "train_macro_f1": round(r["train_macro_f1"], 6),
                "val_macro_f1": round(r["val_macro_f1"], 6),
                "val_macro_f1_std": round(r["val_macro_f1_std"], 6),
                "medium_f1": round(r["medium_f1"], 6),
                "train_val_gap": round(r["train_val_gap"], 6),
                "qwk": round(r["qwk"], 6),
                "severe_err_rate": round(r["severe_err_rate"], 6),
                "train_acc": round(r["train_acc"], 6),
                "val_acc": round(r["val_acc"], 6),
                "decision": r["decision"],
            }
            for r in sweep_records
        ],
        "per_fold_nested_cv": winner["per_fold"],
    }
    cfg_path = V2_OOF_DIR / "v2_step5_mlp_best_config.json"
    cfg_path.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    folds_sha_after = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    assert folds_sha_before == folds_sha_after, "v2_cv_folds.npy modified!"
    print(f"Saved best OOF: {best_oof_path.relative_to(PROJECT_ROOT)} {win_cumul.shape}")
    print(f"Saved config  : {cfg_path.relative_to(PROJECT_ROOT)} | Total time: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
