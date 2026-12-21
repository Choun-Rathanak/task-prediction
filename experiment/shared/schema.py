"""Standardized OOF/Test artifact schema shared across Branches A, B, C, and Meta."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


VALID_BRANCHES = ("branch_a", "branch_b", "branch_c", "meta")
VALID_HEAD_TYPES = ("ordinal_2logit", "softmax_3logit", "regression_1d")


@dataclass
class BranchOOFArtifact:
    model_id: str
    branch: str
    head_type: str
    oof_logits: np.ndarray        # (N, C) raw unclipped logits / scores
    oof_probs_3class: np.ndarray  # (N, 3) [P(Easy), P(Medium), P(Hard)]
    oof_p_ge: np.ndarray          # (N, 2) [P(y>=1), P(y>=2)], monotonic p2 <= p1
    fold_ids: np.ndarray          # (N,) int32
    eval_mask: np.ndarray         # (N,) bool (True on evaluated rows; e.g. all True for 5-fold, fold==0 for gate)
    y_true: np.ndarray            # (N,) int32
    train_macro_f1: float
    metadata: dict[str, Any]
    test_logits: np.ndarray | None = None  # optional, ONLY filled for Branch A Colab exports (never evaluated locally!)


def save_oof_artifact(path: str | Path, artifact: BranchOOFArtifact) -> Path:
    """Validate and save a standardized branch OOF .npz artifact."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if artifact.branch not in VALID_BRANCHES:
        raise ValueError(f"Invalid branch {artifact.branch!r}; expected one of {VALID_BRANCHES}")
    if artifact.head_type not in VALID_HEAD_TYPES:
        raise ValueError(f"Invalid head_type {artifact.head_type!r}; expected one of {VALID_HEAD_TYPES}")

    n = len(artifact.y_true)
    assert artifact.fold_ids.shape == (n,), f"fold_ids shape mismatch: {artifact.fold_ids.shape} vs {(n,)}"
    assert artifact.eval_mask.shape == (n,), f"eval_mask shape mismatch: {artifact.eval_mask.shape} vs {(n,)}"
    assert artifact.oof_probs_3class.shape == (n, 3), f"oof_probs_3class shape mismatch: {artifact.oof_probs_3class.shape}"
    assert artifact.oof_p_ge.shape == (n, 2), f"oof_p_ge shape mismatch: {artifact.oof_p_ge.shape}"
    assert artifact.oof_logits.shape[0] == n, f"oof_logits rows mismatch: {artifact.oof_logits.shape}"

    mask = artifact.eval_mask.astype(bool)
    assert mask.any(), "eval_mask must have at least one True entry"
    assert np.isfinite(artifact.oof_logits[mask]).all(), "Non-finite values in oof_logits[eval_mask]"
    assert np.isfinite(artifact.oof_probs_3class[mask]).all(), "Non-finite values in oof_probs_3class[eval_mask]"
    assert np.isfinite(artifact.oof_p_ge[mask]).all(), "Non-finite values in oof_p_ge[eval_mask]"

    payload: dict[str, Any] = {
        "model_id": np.array(artifact.model_id),
        "branch": np.array(artifact.branch),
        "head_type": np.array(artifact.head_type),
        "oof_logits": artifact.oof_logits.astype(np.float32),
        "oof_probs_3class": artifact.oof_probs_3class.astype(np.float32),
        "oof_p_ge": artifact.oof_p_ge.astype(np.float32),
        "fold_ids": artifact.fold_ids.astype(np.int32),
        "eval_mask": mask,
        "y_true": artifact.y_true.astype(np.int32),
        "train_macro_f1": np.array(float(artifact.train_macro_f1), dtype=np.float64),
        "metadata_json": np.array(json.dumps(artifact.metadata, indent=2)),
    }
    if artifact.test_logits is not None:
        payload["test_logits"] = artifact.test_logits.astype(np.float32)

    np.savez_compressed(out_path, **payload)
    return out_path


def load_oof_artifact(path: str | Path) -> BranchOOFArtifact:
    """Load and validate a standardized branch OOF .npz artifact."""
    data = np.load(Path(path), allow_pickle=False)
    test_logits = data["test_logits"].astype(np.float32) if "test_logits" in data else None
    return BranchOOFArtifact(
        model_id=str(data["model_id"].item()),
        branch=str(data["branch"].item()),
        head_type=str(data["head_type"].item()),
        oof_logits=data["oof_logits"].astype(np.float32),
        oof_probs_3class=data["oof_probs_3class"].astype(np.float32),
        oof_p_ge=data["oof_p_ge"].astype(np.float32),
        fold_ids=data["fold_ids"].astype(np.int32),
        eval_mask=data["eval_mask"].astype(bool),
        y_true=data["y_true"].astype(np.int32),
        train_macro_f1=float(data["train_macro_f1"].item()),
        metadata=json.loads(str(data["metadata_json"].item())),
        test_logits=test_logits,
    )
