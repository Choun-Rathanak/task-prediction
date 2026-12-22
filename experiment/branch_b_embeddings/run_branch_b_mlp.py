"""Branch B (Part 1) — Multi-Branch Full-Dim Fusion MLP with Multi-Objective Loss Diversity.

Key guardrails implemented:
- Strictly reuses locked 5-fold CV (``artifacts/v2_cv_folds.npy``); zero touches of ``taco_test.csv``.
- Does NOT raw-concatenate 2,600+ dims: each embedding block (``gte-Qwen2-1.5B``, ``Qwen3-0.6B``,
  ``BGE-base``) is L2-normalized separately and projected through its own
  ``LayerNorm -> Dropout -> Linear -> LayerNorm -> SiLU -> Dropout`` branch; the 40 in-fold
  scaled domain features pass through a dedicated tabular branch before fusion.
- Strong regularization (input/hidden dropout, AdamW weight decay, cosine LR, gradient clipping)
  + 3-seed averaging per fold with 15% inner stratified early stopping.
- Loss diversity across 3 saved standardized OOF artifacts:
  1. ``branch_b_multibranch_mlp_ordinal`` (2-logit Frank & Hall BCE w/ label smoothing)
  2. ``branch_b_multibranch_mlp_softmax`` (3-class CE + 0.15 expected-score MSE)
  3. ``branch_b_multibranch_mlp_huber``   (1-D Huber ordinal regression + nested-CV calibrated probs)
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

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
    probs_3_to_p_ge,
    softmax_logits_to_probs,
)
from experiment.shared.schema import BranchOOFArtifact, save_oof_artifact  # noqa: E402

OUT_DIR = EXPERIMENT_ROOT / "branch_b_embeddings" / "outputs"
SEEDS = (42, 142, 242)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MultiBranchFusionMLP(nn.Module):
    """Separate LayerNorm + Dropout projection per modality before late fusion."""

    def __init__(
        self,
        d_gte: int,
        d_qwen3: int,
        d_bge: int,
        d_dom: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.gte_proj = nn.Sequential(
            nn.LayerNorm(d_gte),
            nn.Dropout(0.30),
            nn.Linear(d_gte, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.45),
        )
        self.qwen3_proj = nn.Sequential(
            nn.LayerNorm(d_qwen3),
            nn.Dropout(0.30),
            nn.Linear(d_qwen3, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.45),
        )
        self.bge_proj = nn.Sequential(
            nn.LayerNorm(d_bge),
            nn.Dropout(0.35),
            nn.Linear(d_bge, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.45),
        )
        self.dom_proj = nn.Sequential(
            nn.LayerNorm(d_dom),
            nn.Dropout(0.15),
            nn.Linear(d_dom, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.30),
        )

        fused_dim = 128 + 96 + 64 + 32
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.45),
            nn.Linear(96, out_dim),
        )

    def forward(
        self,
        x_gte: torch.Tensor,
        x_qwen3: torch.Tensor,
        x_bge: torch.Tensor,
        x_dom: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.cat(
            [
                self.gte_proj(x_gte),
                self.qwen3_proj(x_qwen3),
                self.bge_proj(x_bge),
                self.dom_proj(x_dom),
            ],
            dim=-1,
        )
        return self.fusion(h)


def compute_loss(logits: torch.Tensor, y: torch.Tensor, objective: str) -> torch.Tensor:
    if objective == "ordinal_2logit":
        t1 = (y >= 1).float()
        t2 = (y >= 2).float()
        targets = torch.stack([t1, t2], dim=1)
        # Gentle label smoothing for calibration & lower variance
        targets_smooth = targets * 0.92 + 0.04
        return nn.functional.binary_cross_entropy_with_logits(logits, targets_smooth)
    if objective == "softmax_3logit":
        ce = nn.functional.cross_entropy(logits, y, label_smoothing=0.04)
        probs = torch.softmax(logits, dim=-1)
        exp_score = probs[:, 1] + 2.0 * probs[:, 2]
        mse = nn.functional.mse_loss(exp_score, y.float())
        return ce + 0.15 * mse
    if objective == "regression_1d":
        return nn.functional.huber_loss(logits.squeeze(-1), y.float(), delta=0.5)
    raise ValueError(f"Unknown objective: {objective}")


def train_one_seed(
    X_tr_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    y_tr: np.ndarray,
    X_va_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    objective: str,
    seed: int,
    max_epochs: int = 45,
    patience: int = 7,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train one regularized seed with 15% inner stratified early stopping."""
    seed_everything(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    sub_tr, sub_es = next(sss.split(np.zeros(len(y_tr)), y_tr))

    t_tr = [torch.from_numpy(x[sub_tr]) for x in X_tr_tuple]
    y_sub_tr = torch.from_numpy(y_tr[sub_tr].astype(np.int64))
    t_es = [torch.from_numpy(x[sub_es]) for x in X_tr_tuple]
    y_sub_es = torch.from_numpy(y_tr[sub_es].astype(np.int64))

    tr_loader = DataLoader(TensorDataset(*t_tr, y_sub_tr), batch_size=batch_size, shuffle=True)

    out_dim = 2 if objective == "ordinal_2logit" else (3 if objective == "softmax_3logit" else 1)
    model = MultiBranchFusionMLP(
        d_gte=X_tr_tuple[0].shape[1],
        d_qwen3=X_tr_tuple[1].shape[1],
        d_bge=X_tr_tuple[2].shape[1],
        d_dom=X_tr_tuple[3].shape[1],
        out_dim=out_dim,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    best_es_loss = float("inf")
    best_state = None
    best_ep = 0
    bad_epochs = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        for b_gte, b_q3, b_bge, b_dom, b_y in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(b_gte, b_q3, b_bge, b_dom)
            loss = compute_loss(out, b_y, objective)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            es_out = model(*t_es)
            es_loss = float(compute_loss(es_out, y_sub_es, objective).item())

        if es_loss < best_es_loss - 1e-4:
            best_es_loss = es_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        va_logits = model(*[torch.from_numpy(x) for x in X_va_tuple]).numpy().astype(np.float32)
        tr_logits = model(*[torch.from_numpy(x) for x in X_tr_tuple]).numpy().astype(np.float32)
    return va_logits, tr_logits, best_ep


def run_objective(
    objective: str,
    model_id: str,
    embs: dict[str, np.ndarray],
    feat_df,
    feature_cols: list[str],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    n = len(y)
    out_dim = 2 if objective == "ordinal_2logit" else (3 if objective == "softmax_3logit" else 1)
    oof_logits = np.zeros((n, out_dim), dtype=np.float32)
    tr_f1s = []
    mean_eps = []

    X_gte = embs["gte_qwen2_15b"]
    X_q3 = embs["qwen3_06b"]
    X_bge = embs["bge_base"]

    for k in range(N_SPLITS):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        X_dom_tr, X_dom_va, _ = fit_transform_domain_fold(feat_df, feature_cols, tr_idx, va_idx)

        X_tr_t = (X_gte[tr_idx], X_q3[tr_idx], X_bge[tr_idx], X_dom_tr)
        X_va_t = (X_gte[va_idx], X_q3[va_idx], X_bge[va_idx], X_dom_va)

        seed_va, seed_tr, eps = [], [], []
        for s in SEEDS:
            va_z, tr_z, ep = train_one_seed(X_tr_t, y[tr_idx], X_va_t, objective, seed=s + k * 10)
            seed_va.append(va_z)
            seed_tr.append(tr_z)
            eps.append(ep)

        va_avg = np.mean(seed_va, axis=0).astype(np.float32)
        tr_avg = np.mean(seed_tr, axis=0).astype(np.float32)
        oof_logits[va_idx] = va_avg
        mean_eps.append(float(np.mean(eps)))

        # Honest train F1 on fold's training split
        if objective == "ordinal_2logit":
            p_ge_tr, _, _ = ordinal_logits_to_probs(tr_avg)
            tr_pred = predict_ordinal_cutoffs(p_ge_tr, 0.5, 0.5)
        elif objective == "softmax_3logit":
            tr_pred = tr_avg.argmax(axis=1)
        else:
            s_tr = tr_avg.squeeze(-1)
            tr_pred = np.where(s_tr >= 1.5, 2, np.where(s_tr >= 0.5, 1, 0))
        tr_f1s.append(float(f1_score(y[tr_idx], tr_pred, average="macro")))

    # Derive calibrated 3-class probabilities
    raw_viol_pct = 0.0
    if objective == "ordinal_2logit":
        p_ge, probs_3, raw_viol_pct = ordinal_logits_to_probs(oof_logits)
    elif objective == "softmax_3logit":
        p_ge, probs_3 = softmax_logits_to_probs(oof_logits)
    else:
        # Strictly in-fold multinomial LogReg mapping 1-D Huber score -> 3-class probabilities
        probs_3 = np.zeros((n, 3), dtype=np.float64)
        for k in range(N_SPLITS):
            tr = folds != k
            va = folds == k
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(oof_logits[tr], y[tr])
            probs_3[va] = lr.predict_proba(oof_logits[va])
        p_ge = probs_3_to_p_ge(probs_3)

    ev = nested_cv_evaluate_probs(probs_3, p_ge, y, folds)
    meta = {
        "model_id": model_id,
        "objective": objective,
        "architecture": "MultiBranchFusionMLP(gte:1536->128, qwen3:1024->96, bge:768->64, dom:40->32 -> fused:320->96->out)",
        "seeds_per_fold": list(SEEDS),
        "mean_es_epoch": round(float(np.mean(mean_eps)), 2),
        "raw_mono_viol_pct": round(raw_viol_pct, 4),
        "train_macro_f1": round(float(np.mean(tr_f1s)), 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "nested_cv": ev,
    }
    save_oof_artifact(
        OUT_DIR / f"{model_id}_oof.npz",
        BranchOOFArtifact(
            model_id=model_id,
            branch="branch_b",
            head_type=objective,
            oof_logits=oof_logits,
            oof_probs_3class=probs_3.astype(np.float32),
            oof_p_ge=p_ge.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1s)),
            metadata=meta,
        ),
    )
    ec = ev["expected_cutoffs"]
    oc = ev["ordinal_cutoffs"]
    cal = ev["calibration"]
    print(
        f"[{model_id}] ({meta['elapsed_sec']:.1f}s, ep={meta['mean_es_epoch']}) | "
        f"TrainF1={meta['train_macro_f1']:.4f} | "
        f"Val(Ord)={oc['macro_f1']:.4f} (Med={oc['medium_f1']:.4f}, QWK={oc['qwk']:.4f}) | "
        f"Val(Exp)={ec['macro_f1']:.4f} (Med={ec['medium_f1']:.4f}, QWK={ec['qwk']:.4f}) | "
        f"NLL={cal['nll']:.4f}",
        flush=True,
    )
    return meta


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    bundle = load_experiment_training_bundle(include_interactions=True)
    embs = load_cached_embeddings(
        names=("gte_qwen2_15b", "qwen3_06b", "bge_base"),
        expected_pid_sha256=bundle["problem_id_sha256"],
        l2_norm=True,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    for objective, mid in [
        ("ordinal_2logit", "branch_b_multibranch_mlp_ordinal"),
        ("softmax_3logit", "branch_b_multibranch_mlp_softmax"),
        ("regression_1d", "branch_b_multibranch_mlp_huber"),
    ]:
        summary[mid] = run_objective(
            objective=objective,
            model_id=mid,
            embs=embs,
            feat_df=bundle["feat_df"],
            feature_cols=bundle["feature_cols"],
            y=bundle["y"],
            folds=bundle["folds"],
        )

    (OUT_DIR / "branch_b_mlp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
