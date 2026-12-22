"""Isolated PyTorch-only worker for Stage 3 Multi-Encoder MLP 100%-train refit.

Kept in a separate process from LightGBM to avoid macOS dual-libomp collisions.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LowVarOrdinalMLP(nn.Module):
    def __init__(self, input_dim: int, in_drop: float = 0.20, h1_drop: float = 0.45, h2_drop: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(h1_drop),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(h2_drop),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    chunks = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device=device, dtype=torch.float32)
        chunks.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.vstack(chunks).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--epochs", type=int, default=21)
    ap.add_argument("--label-smooth", type=float, default=0.05)
    args = ap.parse_args()

    data = np.load(args.in_npz)
    X_tr = data["X_tr"].astype(np.float32)
    Y_tr_raw = data["Y_tr"].astype(np.float32)
    X_te = data["X_te"].astype(np.float32)

    ls = float(args.label_smooth)
    Y_tr_sm = Y_tr_raw * (1.0 - ls) + 0.5 * ls

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    seeds = [42, 1042, 2042]

    tr_acc = np.zeros((len(X_tr), 2), dtype=np.float64)
    te_acc = np.zeros((len(X_te), 2), dtype=np.float64)

    for s in seeds:
        set_all_seeds(s)
        gen = torch.Generator().manual_seed(s)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr_sm)),
            batch_size=256,
            shuffle=True,
            generator=gen,
        )
        model = LowVarOrdinalMLP(input_dim=X_tr.shape[1], in_drop=0.20, h1_drop=0.45, h2_drop=0.45).to(device)
        crit = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
        for _ in range(args.epochs):
            model.train()
            for xb, yb in loader:
                xb = xb.to(device=device, dtype=torch.float32)
                yb = yb.to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        tr_acc += predict_proba(model, X_tr, device=device) / len(seeds)
        te_acc += predict_proba(model, X_te, device=device) / len(seeds)

    np.savez(args.out_npz, tr_probs=tr_acc, te_probs=te_acc, device=np.array([str(device)]))


if __name__ == "__main__":
    main()
