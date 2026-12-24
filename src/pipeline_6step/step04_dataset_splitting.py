"""STEP 04 — Dataset Splitting: locked 5-fold Stratified CV and strict leakage checks.

Reuses ``src.v2_cv_harness`` (``load_v2_folds``, ``verify_v2_folds``, ``iter_v2_folds``)
so every model is evaluated on the exact same locked 5-fold split (``v2_cv_folds.npy``)
while ``taco_test.csv`` remains strictly untouched for modeling.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.pipeline_6step.config import (
    N_SPLITS,
    RANDOM_SEED,
    TACO_TEST_CSV,
    V2_FOLDS_NPY,
    ensure_repo_on_path,
)

ensure_repo_on_path()
from src.v2_cv_harness import (  # noqa: E402
    iter_v2_folds,
    load_v2_folds,
    make_dedup_key,
    verify_v2_folds,
)


def load_locked_cv_splits(
    train_df: pd.DataFrame,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """Load and verify the repository's locked 5-fold stratified split.

    Returns ``(folds, splits, per_fold_dist_df)`` where ``splits`` is a list of
    five ``(train_idx, val_idx)`` tuples covering all 23,189 training rows.
    """
    folds = load_v2_folds(expected_len=len(train_df), folds_path=V2_FOLDS_NPY)
    dist_df = verify_v2_folds(folds, train_df["y_3class"], n_splits=N_SPLITS)
    splits = iter_v2_folds(folds)
    return folds, splits, dist_df


def make_stratified_train_val_split(
    y: np.ndarray | pd.Series,
    val_size: float = 0.20,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a single reproducible stratified train/validation split (e.g., inner ES)."""
    y_arr = np.asarray(y, dtype=int)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    tr_idx, va_idx = next(splitter.split(np.zeros(len(y_arr)), y_arr))
    return tr_idx, va_idx


def verify_zero_leakage(
    train_df: pd.DataFrame,
    folds: np.ndarray,
    check_test_overlap_readonly: bool = True,
) -> dict[str, Any]:
    """Verify zero index overlap, zero cross-fold text duplication, and zero test overlap."""
    splits = iter_v2_folds(folds)
    desc_keys = make_dedup_key(train_df["description"]).to_numpy()

    max_idx_overlap = 0
    max_text_overlap = 0
    fold_sizes: list[dict[str, int]] = []
    for k, (tr_idx, va_idx) in enumerate(splits):
        idx_ov = int(np.intersect1d(tr_idx, va_idx).size)
        text_ov = len(set(desc_keys[tr_idx]) & set(desc_keys[va_idx]))
        max_idx_overlap = max(max_idx_overlap, idx_ov)
        max_text_overlap = max(max_text_overlap, text_ov)
        fold_sizes.append({"fold": int(k), "train_rows": int(len(tr_idx)), "val_rows": int(len(va_idx))})

    test_desc_overlap: int | None = None
    n_test_rows: int | None = None
    if check_test_overlap_readonly and TACO_TEST_CSV.exists():
        # Read-only description column only — never touches labels or features for modeling
        test_desc = pd.read_csv(TACO_TEST_CSV, usecols=["description"])["description"]
        n_test_rows = int(len(test_desc))
        test_desc_overlap = len(set(desc_keys) & set(make_dedup_key(test_desc)))

    folds_sha256 = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    dist_df = verify_v2_folds(folds, train_df["y_3class"], n_splits=N_SPLITS)

    passed = (
        max_idx_overlap == 0
        and max_text_overlap == 0
        and (test_desc_overlap is None or test_desc_overlap == 0)
    )
    if not passed:
        raise AssertionError(
            f"Leakage check failed: idx_overlap={max_idx_overlap}, "
            f"text_overlap={max_text_overlap}, test_overlap={test_desc_overlap}"
        )

    per_fold_table: list[dict[str, Any]] = []
    for k in range(N_SPLITS):
        row = dist_df.loc[k]
        per_fold_table.append(
            {
                "fold": int(k),
                "easy": int(row["0 (Easy)"]),
                "medium": int(row["1 (Medium)"]),
                "hard": int(row["2 (Hard)"]),
                "val_total": int(row["Total"]),
                "train_total": int(len(train_df) - int(row["Total"])),
            }
        )

    return {
        "passed": True,
        "n_splits": N_SPLITS,
        "n_train_rows": int(len(train_df)),
        "n_locked_test_rows": n_test_rows,
        "max_fold_index_overlap": max_idx_overlap,
        "max_fold_description_overlap": max_text_overlap,
        "train_vs_test_description_overlap": test_desc_overlap,
        "folds_file": V2_FOLDS_NPY.name,
        "folds_sha256": folds_sha256,
        "per_fold_stratification": per_fold_table,
    }


if __name__ == "__main__":
    import json
    from src.pipeline_6step.step01_data_collection import load_training_dataset

    df_tr, _ = load_training_dataset(load_bge=False, extract_numeric=False)
    folds, _, _ = load_locked_cv_splits(df_tr)
    audit = verify_zero_leakage(df_tr, folds, check_test_overlap_readonly=True)
    print(json.dumps(audit, indent=2))
