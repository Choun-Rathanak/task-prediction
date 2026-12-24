"""STEP 03 — Feature Engineering: domain/constraint signals, TF-IDF builders & cached embeddings.

Reuses ``src.v2_features`` for deterministic 34 + 6 = 40 non-collinear numeric domain
features, constructs leak-free train-only scikit-learn TF-IDF and numeric scaling
pipelines, and safely loads cached dense semantic embeddings (train split only).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from src.pipeline_6step.config import (
    CACHED_TRAIN_EMBEDDINGS,
    CACHED_TRAIN_EMBEDDING_META,
    CLASS_NAMES,
    EXPECTED_TRAIN_ROWS,
    ensure_repo_on_path,
)

ensure_repo_on_path()
from src.v2_features import (  # noqa: E402
    V2_ALGO_FEATURES,
    V2_CONSTRAINT_FEATURES,
    V2_DOMAIN_FEATURES,
    V2_IO_FEATURES,
    V2_STEP5_INTERACTION_FEATURES,
    add_v2_step5_interactions,
    build_v2_numeric_linear_pipeline,
    extract_v2_domain_features,
    load_v2_cached_features,
)


def load_or_extract_domain_features(
    train_df: pd.DataFrame | None = None,
    include_interactions: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load cached 34 v2 domain features (or extract from raw text) and optionally add 6 interactions.

    Domain features are computed row-wise from raw text before formatting cleanup and
    contain zero dataset-level statistics (no scaling/imputation fit yet), so loading
    cached raw feature values is 100% leak-free.
    """
    if use_cache:
        cached_df, base_cols = load_v2_cached_features()
        dom_df = cached_df[base_cols].astype(np.float64).copy()
        source = "artifacts/v2_train_domain_features.csv"
    else:
        if train_df is None:
            raise ValueError("train_df must be provided when use_cache=False.")
        dom_df = extract_v2_domain_features(train_df)
        base_cols = list(V2_DOMAIN_FEATURES)
        source = "extracted_from_raw_text"

    audit: dict[str, Any] = {
        "source": source,
        "n_rows": int(len(dom_df)),
        "n_base_features": int(len(base_cols)),
        "n_interactions_added": 0,
        "dropped_collinear_interactions": 0,
    }
    if include_interactions:
        dom_df, inter_audit = add_v2_step5_interactions(dom_df, corr_threshold=0.95)
        audit["n_interactions_added"] = len(inter_audit["kept_interactions"])
        audit["dropped_collinear_interactions"] = len(inter_audit["dropped_interactions"])
        audit["interaction_names"] = inter_audit["kept_interactions"]

    feature_cols = list(dom_df.columns)
    audit["n_total_domain_features"] = int(len(feature_cols))
    return dom_df, feature_cols, audit


def build_tfidf_transformer(
    pruned: bool = True,
    title_col: str = "title_clean_v2",
    desc_col: str = "description_clean_v2",
) -> ColumnTransformer:
    """Build a leak-free Word + Char TF-IDF ``ColumnTransformer`` (fit strictly on train folds).

    - ``pruned=True`` matches the low-variance Stage 3 config (``min_df=15/30``, ~19.6k features).
    - ``pruned=False`` matches the full Step 3 config (``min_df=5/10``, ~43k features).
    """
    if pruned:
        title_vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=15, max_features=2000, sublinear_tf=True
        )
        desc_word_vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=15, max_features=10000, sublinear_tf=True
        )
        desc_char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_features=8000, sublinear_tf=True
        )
    else:
        title_vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=3000, sublinear_tf=True
        )
        desc_word_vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True
        )
        desc_char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=20000, sublinear_tf=True
        )

    return ColumnTransformer(
        transformers=[
            ("title_word", title_vec, title_col),
            ("desc_word", desc_word_vec, desc_col),
            ("desc_char", desc_char_vec, desc_col),
        ],
        remainder="drop",
    )


def build_numeric_scaler(feature_names: Sequence[str]) -> ColumnTransformer:
    """Wrap ``src.v2_features.build_v2_numeric_linear_pipeline`` (train-fold fit only)."""
    return build_v2_numeric_linear_pipeline(feature_names=feature_names)


def load_cached_embeddings(
    names: Sequence[str] = ("bge", "qwen3", "gte15b"),
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Load cached L2-normalized **training** dense embeddings and their verified metadata.

    Only training embeddings (23,189 rows) are exposed by this function so held-out test
    embeddings can never be accidentally mixed into preprocessing or CV tuning.
    """
    embeddings: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, Any]] = {}

    for key in names:
        if key not in CACHED_TRAIN_EMBEDDINGS:
            raise ValueError(
                f"Unknown embedding key {key!r}. Choose from {list(CACHED_TRAIN_EMBEDDINGS)}."
            )
        emb_path = CACHED_TRAIN_EMBEDDINGS[key]
        if not emb_path.exists():
            raise FileNotFoundError(f"Cached training embedding not found: {emb_path}")
        arr = np.load(emb_path).astype(np.float32, copy=False)
        if arr.shape[0] != EXPECTED_TRAIN_ROWS:
            raise ValueError(
                f"Embedding {key!r} has {arr.shape[0]} rows, expected {EXPECTED_TRAIN_ROWS}."
            )
        embeddings[key] = arr

        meta_path = CACHED_TRAIN_EMBEDDING_META[key]
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        metadata[key] = {
            "file": emb_path.name,
            "model_name": meta.get("model_name", key),
            "dim": int(arr.shape[1]),
            "n_rows": int(arr.shape[0]),
            "normalized_l2": bool(meta.get("normalized_l2", True)),
            "file_size_mb": meta.get("file_size_mb"),
        }
    return embeddings, metadata


def summarize_feature_groups(
    dom_df: pd.DataFrame,
    y: np.ndarray,
    emb_meta: dict[str, dict[str, Any]],
    tfidf_sample_dims: int | None = None,
) -> dict[str, Any]:
    """Compute feature-group counts and top Spearman correlations with 3-class difficulty."""
    # Domain feature breakdown
    domain_subgroups = {
        "Length, math & sample I/O stats": 20,
        "Algorithmic topic keywords (log1p)": len(V2_ALGO_FEATURES),
        "I/O structure flags": len(V2_IO_FEATURES),
        "Modulo-free constraint bounds": len(V2_CONSTRAINT_FEATURES),
        "Domain interaction terms": sum(1 for c in V2_STEP5_INTERACTION_FEATURES if c in dom_df.columns),
    }

    # Spearman correlation of every domain feature with ordered difficulty y in {0, 1, 2}
    y_arr = np.asarray(y, dtype=float)
    signal_rows: list[dict[str, Any]] = []
    for col in dom_df.columns:
        vals = dom_df[col].to_numpy(dtype=float)
        if np.std(vals) == 0:
            rho = 0.0
        else:
            rho_val = spearmanr(vals, y_arr).statistic
            rho = 0.0 if not np.isfinite(rho_val) else float(rho_val)
        class_means = {
            CLASS_NAMES[c]: round(float(np.mean(vals[y_arr == c])), 3) for c in range(3)
        }
        signal_rows.append(
            {
                "feature": col,
                "spearman_rho": round(rho, 4),
                "abs_rho": round(abs(rho), 4),
                "class_means": class_means,
            }
        )
    signal_rows.sort(key=lambda r: r["abs_rho"], reverse=True)

    dense_total_dim = int(sum(m["dim"] for m in emb_meta.values()))
    return {
        "domain_total_features": int(dom_df.shape[1]),
        "domain_subgroups": domain_subgroups,
        "sparse_tfidf_pruned_dim_approx": int(tfidf_sample_dims) if tfidf_sample_dims else 19600,
        "dense_embeddings": emb_meta,
        "dense_total_dim": dense_total_dim,
        "top_10_numeric_signals": signal_rows[:10],
    }


if __name__ == "__main__":
    from src.pipeline_6step.step01_data_collection import load_training_dataset

    df_tr, _ = load_training_dataset(load_bge=False, extract_numeric=False)
    dom_df, cols, dom_audit = load_or_extract_domain_features(include_interactions=True)
    _, emb_meta = load_cached_embeddings(("bge", "qwen3", "gte15b"))
    summary = summarize_feature_groups(dom_df, df_tr["y_3class"].to_numpy(), emb_meta)
    print(json.dumps({"domain_audit": dom_audit, "feature_summary": summary}, indent=2))
