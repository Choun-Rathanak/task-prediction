"""Leak-free data, locked fold, domain feature, and cached embedding loaders.

STRICT GUARDRAIL: Never reads or touches ``taco_test.csv`` or any test labels.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TASK_PREDICTION_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_PREDICTION_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_PREDICTION_ROOT))

from src.v2_cv_harness import (  # noqa: E402
    ARTIFACTS_DIR,
    EXPECTED_TRAIN_ROWS,
    N_SPLITS,
    RANDOM_SEED,
    load_v2_folds,
)
from src.v2_features import (  # noqa: E402
    V2_ALL_LOG1P_FEATURES,
    add_v2_step5_interactions,
    build_v2_numeric_linear_pipeline,
    load_v2_cached_features,
)

EMBEDDING_FILES = {
    "gte_qwen2_15b": ARTIFACTS_DIR / "train_gte_qwen2_15b.npy",
    "qwen3_06b": ARTIFACTS_DIR / "train_qwen3_emb_06b.npy",
    "bge_base": ARTIFACTS_DIR / "train_bge_head_tail.npy",
}

EMBEDDING_META_FILES = {
    "gte_qwen2_15b": ARTIFACTS_DIR / "train_gte_qwen2_15b_meta.json",
    "qwen3_06b": ARTIFACTS_DIR / "train_qwen3_emb_06b_meta.json",
    "bge_base": ARTIFACTS_DIR / "train_bge_head_tail_meta.json",
}


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization (stateless, zero leakage)."""
    arr = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def compute_problem_id_sha256(problem_ids: pd.Series | np.ndarray) -> str:
    joined = "\n".join(str(x) for x in problem_ids)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load_experiment_training_bundle(
    include_interactions: bool = True,
) -> dict[str, Any]:
    """Load locked training texts, labels, folds, and 40 unscaled domain features.

    Strictly zero touches of ``taco_test.csv``.
    """
    df, base_feature_cols = load_v2_cached_features(ARTIFACTS_DIR)
    assert len(df) == EXPECTED_TRAIN_ROWS, f"Expected {EXPECTED_TRAIN_ROWS} rows, got {len(df)}"

    folds = load_v2_folds(expected_len=len(df))
    y = df["y_3class"].to_numpy(dtype=np.int32)

    base_feat_df = df[base_feature_cols].copy()
    if include_interactions:
        feat_df, inter_audit = add_v2_step5_interactions(base_feat_df, corr_threshold=0.95)
    else:
        feat_df = base_feat_df
        inter_audit = {"n_base_features": len(base_feature_cols), "n_final_features": len(base_feature_cols)}

    feature_cols = list(feat_df.columns)
    X_domain_raw = feat_df.to_numpy(dtype=np.float32)
    pid_sha = compute_problem_id_sha256(df["problem_id"].to_numpy())

    return {
        "df": df,
        "y": y,
        "folds": folds,
        "feature_cols": feature_cols,
        "feat_df": feat_df,
        "X_domain_raw": X_domain_raw,
        "interaction_audit": inter_audit,
        "problem_id_sha256": pid_sha,
    }


def load_cached_embeddings(
    names: tuple[str, ...] = ("gte_qwen2_15b", "qwen3_06b", "bge_base"),
    expected_pid_sha256: str | None = None,
    l2_norm: bool = True,
) -> dict[str, np.ndarray]:
    """Load cached dense embeddings with alignment and NaN/Inf verification."""
    out: dict[str, np.ndarray] = {}
    for name in names:
        path = EMBEDDING_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"Cached embedding missing: {path}")
        arr = np.load(path).astype(np.float32)
        assert arr.shape[0] == EXPECTED_TRAIN_ROWS, f"{name}: expected {EXPECTED_TRAIN_ROWS} rows, got {arr.shape}"
        assert np.isfinite(arr).all(), f"{name}: found NaN or Inf values!"

        meta_path = EMBEDDING_META_FILES.get(name)
        if meta_path and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if expected_pid_sha256 and "problem_id_sha256" in meta:
                assert meta["problem_id_sha256"] == expected_pid_sha256, (
                    f"{name}: problem_id_sha256 mismatch! "
                    f"meta={meta['problem_id_sha256']} vs expected={expected_pid_sha256}"
                )

        out[name] = l2_normalize_rows(arr) if l2_norm else arr
    return out


def audit_domain_features_leakage() -> dict[str, Any]:
    """Verify v2_train_domain_features.npy has zero fold-wide scaling/imputation leakage."""
    npy_path = ARTIFACTS_DIR / "v2_train_domain_features.npy"
    meta_path = ARTIFACTS_DIR / "v2_train_domain_features_meta.json"
    X_npy = np.load(npy_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bundle = load_experiment_training_bundle(include_interactions=True)

    X_csv_base = bundle["df"][meta["feature_columns"]].to_numpy(dtype=np.float32)
    max_abs_diff = float(np.max(np.abs(X_npy - X_csv_base)))
    assert max_abs_diff < 1e-5, f"NPY vs CSV mismatch: {max_abs_diff}"
    assert np.isfinite(X_npy).all(), "Non-finite values in v2_train_domain_features.npy"

    # Check if any column looks pre-standardized (|mean| < 1e-3 and |std - 1| < 1e-3)
    means = X_npy.mean(axis=0)
    stds = X_npy.std(axis=0)
    suspicious_standardized = [
        meta["feature_columns"][i]
        for i in range(X_npy.shape[1])
        if abs(float(means[i])) < 1e-3 and abs(float(stds[i]) - 1.0) < 1e-3
    ]

    # Verify integer/binary columns retain raw discrete values
    int_like_cols = ["title_word_count", "desc_word_count", "num_samples", "has_mod_1e9_7", "has_mod_998244353"]
    discrete_ok = {}
    for c in int_like_cols:
        idx = meta["feature_columns"].index(c)
        vals = X_npy[:, idx]
        discrete_ok[c] = bool(np.allclose(vals, np.round(vals), atol=1e-5))

    # Verify cross-fold distribution stability (stratified folds should have similar means, not exact zero)
    folds = bundle["folds"]
    fold_means_desc_wc = [
        round(float(X_npy[folds == k, meta["feature_columns"].index("desc_word_count")].mean()), 3)
        for k in range(N_SPLITS)
    ]

    return {
        "status": "PASSED_ZERO_LEAKAGE" if (not suspicious_standardized and all(discrete_ok.values())) else "WARNING",
        "npy_shape": list(X_npy.shape),
        "n_features_with_interactions": len(bundle["feature_cols"]),
        "max_abs_diff_npy_vs_csv": max_abs_diff,
        "has_nan_or_inf": bool(not np.isfinite(X_npy).all()),
        "suspicious_pre_standardized_cols": suspicious_standardized,
        "raw_discrete_columns_intact": discrete_ok,
        "desc_word_count_fold_means": fold_means_desc_wc,
        "problem_id_sha256": bundle["problem_id_sha256"],
        "folds_n_splits": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "scaling_policy": "Raw unscaled features cached; SimpleImputer(median) + log1p + StandardScaler fit strictly inside each CV fold via build_v2_numeric_linear_pipeline().",
    }


def fit_transform_domain_fold(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Fit median->log1p->StandardScaler strictly on tr_idx and transform tr/va."""
    pipe = build_v2_numeric_linear_pipeline(feature_cols)
    X_tr = pipe.fit_transform(feat_df.iloc[tr_idx][feature_cols]).astype(np.float32)
    X_va = pipe.transform(feat_df.iloc[va_idx][feature_cols]).astype(np.float32)
    return X_tr, X_va, pipe


__all__ = [
    "ARTIFACTS_DIR",
    "EMBEDDING_FILES",
    "EXPECTED_TRAIN_ROWS",
    "EXPERIMENT_ROOT",
    "N_SPLITS",
    "RANDOM_SEED",
    "TASK_PREDICTION_ROOT",
    "V2_ALL_LOG1P_FEATURES",
    "audit_domain_features_leakage",
    "fit_transform_domain_fold",
    "l2_normalize_rows",
    "load_cached_embeddings",
    "load_experiment_training_bundle",
]
