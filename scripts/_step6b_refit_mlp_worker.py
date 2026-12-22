"""Isolated PyTorch-only worker for Step 6B MLP full-train refit.

Kept in a separate process from LightGBM to prevent macOS dual-libomp collisions.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class OrdinalTabularMLP(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.40) -> None:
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
    ap.add_argument("--dropout", type=float, required=True)
    ap.add_argument("--weight-decay", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    data = np.load(args.in_npz)
    X_tr = data["X_tr"].astype(np.float32)
    Y_tr = data["Y_tr"].astype(np.float32)
    X_te = data["X_te"].astype(np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    set_all_seeds(args.seed)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
        generator=gen,
    )

    model = OrdinalTabularMLP(input_dim=X_tr.shape[1], dropout=args.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=args.weight_decay)

    for _ in range(args.epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    tr_probs = predict_proba(model, X_tr, device=device)
    te_probs = predict_proba(model, X_te, device=device)
    np.savez(args.out_npz, tr_probs=tr_probs, te_probs=te_probs, device=np.array([str(device)]))


if __name__ == "__main__":
    main()
