"""STEP 01 — Data Collection: load training records and run safe read-only schema audits.

Wraps ``src.v2_cv_harness.load_v2_training_data`` so downstream steps always receive
the exact 23,189-row 3-class training set (Easy=0, Medium=1, Hard=2) without ever
opening or fitting on ``taco_test.csv`` or ``taco_val.csv``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.pipeline_6step.config import (
    CLASS_NAMES,
    ID_TO_CLASS_NAME,
    RAW_TO_3CLASS,
    TACO_COMBINED_CSV,
    TACO_TEST_CSV,
    TACO_TRAIN_CSV,
    ensure_repo_on_path,
)

ensure_repo_on_path()
from src.v2_cv_harness import load_v2_training_data  # noqa: E402


def load_training_dataset(
    load_bge: bool = False,
    extract_numeric: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Load the verified 23,189-row 3-class training DataFrame (no test/val touches).

    Note: ``src.v2_cv_harness.load_v2_training_data`` reconstructs the exact merged
    3-class training split from ``taco_clean_combined.csv``, ``taco_train.csv``, and
    ``taco_preprocessed.csv`` keys so held-out test/val CSVs are never opened.
    """
    return load_v2_training_data(load_bge=load_bge, extract_numeric=extract_numeric)


def audit_raw_combined_sources() -> dict[str, Any]:
    """Read-only summary of upstream processed CSVs (combined pool and base train split)."""
    comb = pd.read_csv(TACO_COMBINED_CSV, low_memory=False)
    train_base = pd.read_csv(TACO_TRAIN_CSV, low_memory=False)

    comb_raw_cls = comb["problem_class"].fillna("").astype(str).str.strip().str.lower()
    comb_3class = comb_raw_cls.map(RAW_TO_3CLASS)
    empty_sio_comb = int(comb["sample_io"].fillna("").astype(str).str.strip().isin(["", "[]"]).sum())

    return {
        "taco_clean_combined_rows": int(len(comb)),
        "taco_clean_combined_cols": list(comb.columns),
        "taco_clean_combined_nulls": {k: int(v) for k, v in comb.isna().sum().to_dict().items()},
        "taco_clean_combined_empty_sample_io": empty_sio_comb,
        "taco_clean_combined_raw_5class": {
            str(k): int(v) for k, v in comb_raw_cls.value_counts().to_dict().items()
        },
        "taco_clean_combined_3class": {
            ID_TO_CLASS_NAME[int(k)]: int(v)
            for k, v in comb_3class.value_counts().sort_index().to_dict().items()
        },
        "taco_train_base_rows": int(len(train_base)),
        "taco_train_base_nulls": {k: int(v) for k, v in train_base.isna().sum().to_dict().items()},
    }


def audit_training_dataset(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute verified schema, class balance, missing-value, and text-length statistics."""
    n_rows = int(len(train_df))
    y_counts = train_df["y_3class"].value_counts().sort_index().to_dict()
    class_distribution = {
        ID_TO_CLASS_NAME[int(k)]: {
            "class_id": int(k),
            "count": int(v),
            "pct": round(float(v) / n_rows * 100.0, 2),
        }
        for k, v in y_counts.items()
    }

    title_raw = train_df["title_raw"].fillna("").astype(str)
    desc_raw = train_df["description_raw"].fillna("").astype(str)
    title_words = title_raw.str.split().str.len()
    desc_words = desc_raw.str.split().str.len()
    empty_sio = int(train_df["sample_io"].fillna("").astype(str).str.strip().isin(["", "[]"]).sum())

    per_class_desc_words: dict[str, dict[str, float]] = {}
    for cid, cname in enumerate(CLASS_NAMES):
        sub = desc_words[train_df["y_3class"] == cid]
        per_class_desc_words[cname] = {
            "median": float(np.median(sub)),
            "mean": round(float(np.mean(sub)), 1),
            "p90": float(np.percentile(sub, 90)),
        }

    core_cols = ["title_raw", "description_raw", "sample_io", "y_3class", "label_name"]
    null_counts = {c: int(train_df[c].isna().sum()) for c in core_cols if c in train_df.columns}

    return {
        "n_train_rows": n_rows,
        "n_columns": int(train_df.shape[1]),
        "core_columns": core_cols,
        "null_counts_core": null_counts,
        "empty_sample_io_count": empty_sio,
        "empty_sample_io_pct": round(empty_sio / n_rows * 100.0, 2),
        "class_distribution": class_distribution,
        "title_word_count": {
            "median": float(np.median(title_words)),
            "mean": round(float(np.mean(title_words)), 2),
            "p90": float(np.percentile(title_words, 90)),
            "max": int(title_words.max()),
        },
        "desc_word_count": {
            "median": float(np.median(desc_words)),
            "mean": round(float(np.mean(desc_words)), 1),
            "p90": float(np.percentile(desc_words, 90)),
            "max": int(desc_words.max()),
        },
        "per_class_desc_words": per_class_desc_words,
    }


def inspect_test_schema_readonly() -> dict[str, Any]:
    """Strictly read-only schema & class-count check on locked ``taco_test.csv``.

    Never returns raw texts or labels for fitting, scaling, or tuning.
    """
    test_df = pd.read_csv(TACO_TEST_CSV, low_memory=False)
    raw_cls = test_df["problem_class"].fillna("").astype(str).str.strip().str.lower()
    y3 = raw_cls.map(RAW_TO_3CLASS)
    n_test = int(len(test_df))
    empty_sio = int(test_df["sample_io"].fillna("").astype(str).str.strip().isin(["", "[]"]).sum())

    return {
        "status": "READ_ONLY_LOCKED",
        "n_test_rows": n_test,
        "columns": list(test_df.columns),
        "null_counts": {k: int(v) for k, v in test_df.isna().sum().to_dict().items()},
        "empty_sample_io_count": empty_sio,
        "class_distribution": {
            ID_TO_CLASS_NAME[int(k)]: {
                "count": int(v),
                "pct": round(float(v) / n_test * 100.0, 2),
            }
            for k, v in y3.value_counts().sort_index().to_dict().items()
        },
    }


if __name__ == "__main__":
    import json

    df_train, _ = load_training_dataset(load_bge=False, extract_numeric=False)
    report = {
        "upstream": audit_raw_combined_sources(),
        "train_audit": audit_training_dataset(df_train),
        "test_readonly_schema": inspect_test_schema_readonly(),
    }
    print(json.dumps(report, indent=2))
