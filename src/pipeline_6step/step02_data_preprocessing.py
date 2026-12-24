"""STEP 02 — Data Preprocessing: stateless text cleaning, shortcut stripping & validation.

Wraps ``src.v2_features.clean_text_for_tfidf`` (stateless deterministic cleaning that
removes platform/Markdown/LaTeX shortcuts while preserving mathematical operators and
numeric constraints like ``10^5`` and ``<=``) and audits upstream row filtering.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from src.pipeline_6step.config import (
    EXPECTED_TRAIN_ROWS,
    TACO_COMBINED_CSV,
    V2_MARKDOWN_AUDIT_JSON,
    ensure_repo_on_path,
)

ensure_repo_on_path()
from src.v2_cv_harness import clean_text_field, make_dedup_key  # noqa: E402
from src.v2_features import clean_text_for_tfidf, load_v2_cached_features  # noqa: E402

# Regexes matching formatting artifacts / platform shortcuts audited before vs. after cleaning
ARTIFACT_PATTERNS: dict[str, re.Pattern[str]] = {
    "Platform section headers (---Sec---)": re.compile(r"-{4,}\s*[A-Za-z0-9 :/_()]{1,35}\s*-{4,}"),
    "Inline backticks (`code`)": re.compile(r"`[^`]+`"),
    "LaTeX commands (\\le, \\sum, ...)": re.compile(r"\\[a-zA-Z]+"),
    "Markdown code fences (```)": re.compile(r"```"),
    "Placeholder [IMAGE] tokens": re.compile(r"\[IMAGE\]", flags=re.IGNORECASE),
    "HTML tags (<p>, <br>, ...)": re.compile(
        r"</?(?:p|br|div|span|pre|code|b|i|em|strong|sub|sup|ul|ol|li|table|img)\b[^>]*>",
        flags=re.IGNORECASE,
    ),
}


def clean_text_series(series: pd.Series) -> pd.Series:
    """Apply deterministic v2 shortcut-stripping text cleaning to a pandas Series."""
    return series.fillna("").astype(str).map(clean_text_for_tfidf)


def preprocess_training_frame(
    train_df: pd.DataFrame,
    use_cached_clean: bool = True,
) -> pd.DataFrame:
    """Attach ``title_clean_v2`` and ``description_clean_v2`` to the training DataFrame.

    When ``use_cached_clean=True`` and ``artifacts/v2_train_domain_features.csv`` is
    available and aligned on ``problem_id``, reuses the cached cleaned strings for speed;
    otherwise computes them directly via ``clean_text_for_tfidf``.
    """
    out = train_df.copy()
    loaded_cache = False
    if use_cached_clean:
        try:
            cached_df, _ = load_v2_cached_features()
            if len(cached_df) == len(out) and (
                cached_df["problem_id"].to_numpy() == out["problem_id"].to_numpy()
            ).all():
                out["title_clean_v2"] = cached_df["title_clean_v2"].fillna("").astype(str).to_numpy()
                out["description_clean_v2"] = (
                    cached_df["description_clean_v2"].fillna("").astype(str).to_numpy()
                )
                loaded_cache = True
        except FileNotFoundError:
            loaded_cache = False

    if not loaded_cache:
        out["title_clean_v2"] = clean_text_series(out["title_raw"])
        out["description_clean_v2"] = clean_text_series(out["description_raw"])

    out["sample_io_missing"] = (
        out["sample_io"].fillna("").astype(str).str.strip().isin(["", "[]"]).astype(int)
    )
    return out


def audit_upstream_row_filtering() -> dict[str, int]:
    """Reproduce exact row-filtering counts on ``taco_clean_combined.csv`` (read-only)."""
    raw = pd.read_csv(TACO_COMBINED_CSV, low_memory=False)
    t_c = raw["title"].fillna("").astype(str).map(clean_text_field)
    d_c = raw["description"].fillna("").astype(str).map(clean_text_field)
    dk = make_dedup_key(d_c)

    short_mask = (d_c.str.len() < 20) | (t_c.str.len() < 2)
    after_short = raw[~short_mask].copy()
    after_short["_dk"] = dk[~short_mask]

    conflict_mask = after_short.groupby("_dk")["problem_class"].transform("nunique") > 1
    after_conflict = after_short[~conflict_mask]
    exact_dups = int(len(after_conflict) - after_conflict["_dk"].nunique())

    return {
        "raw_combined_rows": int(len(raw)),
        "dropped_short_rows": int(short_mask.sum()),
        "dropped_conflicting_label_rows": int(conflict_mask.sum()),
        "dropped_duplicate_descriptions": exact_dups,
        "unique_clean_pool_rows": int(after_conflict["_dk"].nunique()),
    }


def audit_cleaning_and_shortcuts(
    train_df: pd.DataFrame,
    clean_desc: pd.Series,
) -> dict[str, Any]:
    """Measure exact before/after formatting artifact counts and shortcut audit deltas."""
    raw_d = train_df["description_raw"].fillna("").astype(str)
    cln_d = clean_desc.fillna("").astype(str)
    n_rows = int(len(train_df))

    artifact_counts: dict[str, dict[str, int | float]] = {}
    for label, pat in ARTIFACT_PATTERNS.items():
        before = int(raw_d.str.contains(pat, regex=True).sum())
        after = int(cln_d.str.contains(pat, regex=True).sum())
        artifact_counts[label] = {
            "before": before,
            "before_pct": round(before / n_rows * 100.0, 2),
            "after": after,
            "removed": before - after,
        }

    empty_sio = int(train_df["sample_io"].fillna("").astype(str).str.strip().isin(["", "[]"]).sum())
    modified_rows = int((raw_d != cln_d).sum())

    md_audit_delta = None
    if V2_MARKDOWN_AUDIT_JSON.exists():
        md_data = json.loads(V2_MARKDOWN_AUDIT_JSON.read_text(encoding="utf-8"))
        ens_delta = md_data.get("comparisons", {}).get(
            "v1 Locked Ensemble (0.70 LR + 0.30 LGBM)", {}
        ).get("delta", {})
        md_audit_delta = {
            "rows_modified_md_audit": int(md_data.get("rows_modified", 0)),
            "rows_modified_md_pct": float(md_data.get("rows_modified_pct", 0.0)),
            "v1_ensemble_cv_f1_delta": float(ens_delta.get("macro_f1", 0.0)),
        }

    return {
        "n_train_rows": n_rows,
        "rows_modified_by_v2_cleaner": modified_rows,
        "rows_modified_pct": round(modified_rows / n_rows * 100.0, 2),
        "empty_sample_io_handled_as_zeros": empty_sio,
        "empty_sample_io_pct": round(empty_sio / n_rows * 100.0, 2),
        "artifact_cleanup": artifact_counts,
        "upstream_row_filtering": audit_upstream_row_filtering(),
        "markdown_proxy_audit": md_audit_delta,
    }


def get_clean_before_after_example(
    train_df: pd.DataFrame,
    clean_desc: pd.Series,
    max_chars: int = 260,
) -> dict[str, str]:
    """Select a real training problem that clearly illustrates shortcut stripping."""
    raw_d = train_df["description_raw"].fillna("").astype(str)
    cln_d = clean_desc.fillna("").astype(str)

    for idx in range(len(train_df)):
        rd = raw_d.iloc[idx]
        cd = cln_d.iloc[idx]
        has_header = bool(ARTIFACT_PATTERNS["Platform section headers (---Sec---)"].search(rd))
        has_latex = bool(ARTIFACT_PATTERNS["LaTeX commands (\\le, \\sum, ...)"].search(rd))
        if has_header and has_latex and 200 <= len(rd) <= 900:
            return {
                "row_idx": str(int(train_df["row_idx"].iloc[idx])),
                "title": str(train_df["title_raw"].iloc[idx]),
                "label": str(train_df["label_name"].iloc[idx]),
                "raw_snippet": rd[:max_chars].replace("\n", " ") + ("..." if len(rd) > max_chars else ""),
                "clean_snippet": cd[:max_chars] + ("..." if len(cd) > max_chars else ""),
            }

    # Fallback: first row with a platform header or backticks
    for idx in range(len(train_df)):
        rd = raw_d.iloc[idx]
        cd = cln_d.iloc[idx]
        if rd != cd and ("-----" in rd or "`" in rd) and len(rd) >= 150:
            return {
                "row_idx": str(int(train_df["row_idx"].iloc[idx])),
                "title": str(train_df["title_raw"].iloc[idx]),
                "label": str(train_df["label_name"].iloc[idx]),
                "raw_snippet": rd[:max_chars].replace("\n", " ") + ("..." if len(rd) > max_chars else ""),
                "clean_snippet": cd[:max_chars] + ("..." if len(cd) > max_chars else ""),
            }

    return {
        "row_idx": "0",
        "title": str(train_df["title_raw"].iloc[0]),
        "label": str(train_df["label_name"].iloc[0]),
        "raw_snippet": str(raw_d.iloc[0])[:max_chars],
        "clean_snippet": str(cln_d.iloc[0])[:max_chars],
    }


def validate_preprocessed_frame(df: pd.DataFrame) -> dict[str, bool | int]:
    """Validate zero NaNs, zero empty descriptions, and exact expected row count."""
    n_rows = int(len(df))
    null_title = int(df["title_clean_v2"].isna().sum())
    null_desc = int(df["description_clean_v2"].isna().sum())
    empty_desc = int((df["description_clean_v2"].astype(str).str.strip().str.len() == 0).sum())
    passed = (
        n_rows == EXPECTED_TRAIN_ROWS
        and null_title == 0
        and null_desc == 0
        and empty_desc == 0
    )
    if not passed:
        raise AssertionError(
            f"Preprocessing validation failed: rows={n_rows}, null_title={null_title}, "
            f"null_desc={null_desc}, empty_desc={empty_desc}"
        )
    return {
        "passed": True,
        "n_rows": n_rows,
        "null_title_clean": null_title,
        "null_desc_clean": null_desc,
        "empty_desc_clean": empty_desc,
    }


if __name__ == "__main__":
    from src.pipeline_6step.step01_data_collection import load_training_dataset

    df_tr, _ = load_training_dataset(load_bge=False, extract_numeric=False)
    df_prep = preprocess_training_frame(df_tr, use_cached_clean=True)
    val = validate_preprocessed_frame(df_prep)
    audit = audit_cleaning_and_shortcuts(df_prep, df_prep["description_clean_v2"])
    ex = get_clean_before_after_example(df_prep, df_prep["description_clean_v2"])
    print(json.dumps({"validation": val, "audit": audit, "example": ex}, indent=2))
