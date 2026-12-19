"""Locked, leak-free 5-fold CV harness for the v2 3-class modeling cycle.

Provides:
- Deterministic 5-fold split generation & loading stratified strictly on 3-class
  ``y_3class`` (Easy=0, Medium=1, Hard=2)
- Exact training dataset loader (23,189 rows + 21 domain features + cached BGE embeddings)
  with ZERO reads or touches of ``taco_test.csv`` or ``taco_val.csv``
- Shared 3-class evaluation metrics (Macro F1, Medium F1, QWK, Severe Error Rate, Accuracy)
- Experiment tracker logging to ``results/v2_experiment_tracker.csv`` and OOF probability saving
  to ``results/v2_oof/<exp_id>_oof.npy``
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# ---------------------------------------------------------------------------
# Project paths & locked v2 artifact locations
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"

V2_FOLDS_NPY = ARTIFACTS_DIR / "v2_cv_folds.npy"
V2_FOLDS_CSV = ARTIFACTS_DIR / "v2_cv_folds.csv"
V2_TRACKER_CSV = RESULTS_DIR / "v2_experiment_tracker.csv"
V2_OOF_DIR = RESULTS_DIR / "v2_oof"
BGE_EMBEDDINGS_PATH = ARTIFACTS_DIR / "train_bge_head_tail.npy"

# ---------------------------------------------------------------------------
# Exact dataset & 3-class label constants (Easy=0, Medium=1, Hard=2)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_SPLITS = 5
EXPECTED_TRAIN_ROWS = 23189

_RAW_TO_3CLASS = {
    "easy": 0,
    "medium": 1,
    "medium_hard": 1,
    "hard": 2,
    "very_hard": 2,
}
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["Easy", "Medium", "Hard"]
ID_TO_CLASS_NAME = {0: "Easy", 1: "Medium", 2: "Hard"}

VALID_BRANCHES = ("lr", "lgb", "svm", "mlp", "modernbert", "ensemble")
VALID_DECISIONS = ("baseline", "keep", "revert")

TRACKER_COLUMNS = [
    "exp_id",
    "branch",
    "change_summary",
    "train_macro_f1",
    "val_macro_f1",
    "val_macro_f1_std",
    "medium_f1",
    "train_val_gap",
    "qwk",
    "severe_err_rate",
    "decision",
    "timestamp",
]

NUMERIC_FEATURES = [
    "title_word_count",
    "desc_word_count",
    "desc_char_count",
    "desc_line_count",
    "max_power_of_10",
    "has_mod_1e9_7",
    "has_mod_998244353",
    "mod_word_count",
    "count_le",
    "count_ge",
    "count_lt",
    "count_gt",
    "count_caret",
    "count_percent",
    "count_sum",
    "count_prod",
    "num_samples",
    "avg_input_chars",
    "avg_output_chars",
    "avg_input_lines",
    "avg_output_lines",
]

# ---------------------------------------------------------------------------
# Exact E1 text cleaning & Step 2 domain feature regexes (reused from v1)
# ---------------------------------------------------------------------------
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]{1,80})\]\([^)]*\)?")
_MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#-]*")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
_IMAGE_TOKEN_RE = re.compile(r"\[IMAGE\]", flags=re.IGNORECASE)
_CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u00a0": " ",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "×": "*",
        "·": "*",
        "−": "-",
        "–": "-",
        "—": " - ",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "…": "...",
        "∑": "sum ",
        "∏": "prod ",
        "∞": "infinity",
    }
)

_LATEX_CLEAN_RULES = [
    (re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\(?:text|textrm|textbf|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\leq?(?![a-zA-Z])"), "<="),
    (re.compile(r"\\geq?(?![a-zA-Z])"), ">="),
    (re.compile(r"\\neq?(?![a-zA-Z])"), "!="),
    (re.compile(r"\\(?:cdot|times)(?![a-zA-Z])"), "*"),
    (re.compile(r"\\(?:ldots|cdots|dots)(?![a-zA-Z])"), "..."),
    (re.compile(r"\\prime(?![a-zA-Z])"), "'"),
    (re.compile(r"\\sum(?![a-zA-Z])"), "sum"),
    (re.compile(r"\\prod(?![a-zA-Z])"), "prod"),
    (
        re.compile(r"\\(?:min|max|log|gcd|lcm|sin|cos|tan|sqrt)(?![a-zA-Z])"),
        lambda m: m.group(0)[1:],
    ),
    (re.compile(r"\\([%_{}&$#])"), r"\1"),
    (re.compile(r"\\(?:left|right|displaystyle|limits|quad|qquad|,|;|!)(?![a-zA-Z])"), " "),
    (re.compile(r"\\[a-zA-Z]+"), " "),
    (re.compile(r"\\\\"), " "),
    (re.compile(r"\\"), " "),
    (re.compile(r"\s*-----[^-]{1,25}-----\s*"), " "),
    (re.compile(r"\s*------\s*"), " "),
]

_POW10_EXP_RE = re.compile(
    r"10\s*(?:\^|\*\*)\s*\{?\s*(\d{1,2})\s*\}?|(?<![a-zA-Z0-9])1[eE]\+?(\d{1,2})\b"
)
_POW10_LIT_RE = re.compile(r"(?<!\d)1((?:,000| 000)+|0{2,})(?!\d)")
_MOD_1E9_7_RE = re.compile(r"10\s*(?:\^|\*\*)\s*\{?\s*9\s*\}?\s*\+\s*7|1[,\s]?000[,\s]?000[,\s]?007")
_MOD_998_RE = re.compile(r"998[,\s]?244[,\s]?353")
_MOD_WORD_RE = re.compile(r"\b(?:modulo|mod)\b", flags=re.IGNORECASE)
_LE_RE = re.compile(r"<=|≤|\\leq?(?![a-zA-Z])")
_GE_RE = re.compile(r">=|≥|\\geq?(?![a-zA-Z])")
_LT_RE = re.compile(r"(?<![<=])<(?![=])")
_GT_RE = re.compile(r"(?<![>=])>(?![=])")
_CARET_RE = re.compile(r"\^")
_PCT_RE = re.compile(r"%")
_SUM_RE = re.compile(r"\bsum\b|∑|\\sum(?![a-zA-Z])", flags=re.IGNORECASE)
_PROD_RE = re.compile(r"\bprod(?:uct)?\b|∏|\\prod(?![a-zA-Z])", flags=re.IGNORECASE)


def clean_text_field(text: object) -> str:
    """Exact E1 text cleaning rule used across v1 Steps 1-5."""
    if pd.isna(text):
        return ""
    s = html.unescape(str(text))
    s = _CTRL_ZW_RE.sub("", s)
    s = s.translate(_UNICODE_REPLACEMENTS)
    s = _IMAGE_TOKEN_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _MD_FENCE_RE.sub(" ", s)
    s = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    s = _MD_HEADING_RE.sub(" ", s)
    s = s.replace("**", "").replace("`", "")
    for pat, repl in _LATEX_CLEAN_RULES:
        s = pat.sub(repl, s)
    s = s.replace("$$", " ").replace("$", " ")
    s = re.sub(r"\b(modulo|mod)(\d+)", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"([.!?])([A-Z][a-z])", r"\1 \2", s)
    s = re.sub(r"([)\]])([A-Za-z]{2,})", r"\1 \2", s)
    s = re.sub(
        r"([a-z]{3,})(The|This|There|These|Each|Every|You|Your|Given|Print|Output|Input|"
        r"Find|For|If|In|On|We|Let|It|Here|Write|Return|Determine|Calculate|Count|Consider|"
        r"Suppose|Constraints|Note|Example|Sample)\b",
        r"\1 \2",
        s,
    )
    return _WHITESPACE_RE.sub(" ", s).strip()


def make_dedup_key(series: pd.Series) -> pd.Series:
    return series.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def _extract_max_power_of_10(text: str) -> int:
    best = 0
    for m in _POW10_EXP_RE.finditer(text):
        k = int(m.group(1) or m.group(2))
        if k <= 30 and k > best:
            best = k
    for m in _POW10_LIT_RE.finditer(text):
        zeros = m.group(1).count("0")
        if zeros <= 30 and zeros > best:
            best = zeros
    return best


def _parse_sample_io_features(sample_io_str: object) -> tuple[int, float, float, float, float]:
    if not isinstance(sample_io_str, str) or not sample_io_str.strip():
        return 0, 0.0, 0.0, 0.0, 0.0
    try:
        items = json.loads(sample_io_str)
        if not isinstance(items, list) or len(items) == 0:
            return 0, 0.0, 0.0, 0.0, 0.0
        ic, oc, il, ol = [], [], [], []
        for item in items:
            if not isinstance(item, dict):
                continue
            inp = item.get("input", "")
            out = item.get("output", "")
            if isinstance(inp, list):
                inp = "\n".join(map(str, inp))
            if isinstance(out, list):
                out = "\n".join(map(str, out))
            inp = "" if inp is None else str(inp)
            out = "" if out is None else str(out)
            ic.append(len(inp))
            oc.append(len(out))
            il.append(len(inp.strip().splitlines()) if inp.strip() else 0)
            ol.append(len(out.strip().splitlines()) if out.strip() else 0)
        if not ic:
            return 0, 0.0, 0.0, 0.0, 0.0
        return len(ic), float(np.mean(ic)), float(np.mean(oc)), float(np.mean(il)), float(np.mean(ol))
    except Exception:
        return 0, 0.0, 0.0, 0.0, 0.0


def extract_numeric_features(
    title_raw: pd.Series,
    description_raw: pd.Series,
    sample_io: pd.Series,
    index: pd.Index,
) -> pd.DataFrame:
    """Extract the 21 Step 2 raw-text and sample_io domain features."""
    records = []
    for t_raw, d_raw, sio in zip(title_raw, description_raw, sample_io):
        n_s, a_ic, a_oc, a_il, a_ol = _parse_sample_io_features(sio)
        records.append(
            {
                "title_word_count": len(t_raw.split()),
                "desc_word_count": len(d_raw.split()),
                "desc_char_count": len(d_raw),
                "desc_line_count": d_raw.count("\n") + d_raw.count("\\n") + 1,
                "max_power_of_10": _extract_max_power_of_10(d_raw),
                "has_mod_1e9_7": int(bool(_MOD_1E9_7_RE.search(d_raw))),
                "has_mod_998244353": int(bool(_MOD_998_RE.search(d_raw))),
                "mod_word_count": len(_MOD_WORD_RE.findall(d_raw)),
                "count_le": len(_LE_RE.findall(d_raw)),
                "count_ge": len(_GE_RE.findall(d_raw)),
                "count_lt": len(_LT_RE.findall(d_raw)),
                "count_gt": len(_GT_RE.findall(d_raw)),
                "count_caret": len(_CARET_RE.findall(d_raw)),
                "count_percent": len(_PCT_RE.findall(d_raw)),
                "count_sum": len(_SUM_RE.findall(d_raw)),
                "count_prod": len(_PROD_RE.findall(d_raw)),
                "num_samples": n_s,
                "avg_input_chars": a_ic,
                "avg_output_chars": a_oc,
                "avg_input_lines": a_il,
                "avg_output_lines": a_ol,
            }
        )
    return pd.DataFrame(records, index=index)[NUMERIC_FEATURES].astype(float)


def load_v2_training_data(
    load_bge: bool = True,
    extract_numeric: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Load the exact 23,189-row 3-class training dataset without touching taco_test.csv or taco_val.csv.

    Uses ``taco_clean_combined.csv``, ``taco_train.csv``, and ``taco_preprocessed.csv``
    (whose description keys equal the union of train, val, and test) so held-out test/val
    files are never opened or accessed. Only 3-class target columns (``y_3class`` and
    ``label_name``) are exposed.

    Returns
    -------
    merged_df : pd.DataFrame
        Exact 23,189 training rows in canonical row order with columns
        ``row_idx``, ``problem_id``, ``title``, ``description``, ``title_raw``,
        ``description_raw``, ``sample_io``, ``y_3class`` (0=Easy, 1=Medium, 2=Hard),
        ``label_name``, and optionally the 21 ``NUMERIC_FEATURES``.
    X_emb : np.ndarray | None
        Cached L2-normalized BGE embeddings of shape ``(23189, 768)`` (float32) if
        ``load_bge=True``, else ``None``.
    """
    full_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_clean_combined.csv", low_memory=False)
    raw_cls = full_df["problem_class"].fillna("").astype(str).str.strip().str.lower()
    full_df = full_df[raw_cls.isin(_RAW_TO_3CLASS)].copy()
    full_df["_raw_cls"] = raw_cls[raw_cls.isin(_RAW_TO_3CLASS)]
    full_df["y_3class"] = full_df["_raw_cls"].map(_RAW_TO_3CLASS).astype(int)
    full_df["title_raw"] = full_df["title"].fillna("").astype(str)
    full_df["description_raw"] = full_df["description"].fillna("").astype(str)
    full_df["title"] = full_df["title_raw"].map(clean_text_field)
    full_df["description"] = full_df["description_raw"].map(clean_text_field)
    full_df["_dedup_key"] = make_dedup_key(full_df["description"])
    full_df["_io_len"] = (
        full_df["sample_io"]
        .fillna("[]")
        .astype(str)
        .map(lambda s: 0 if s.strip() == "[]" else len(s))
    )
    full_df["_title_len"] = full_df["title"].astype(str).str.len()
    full_df = full_df[
        ~((full_df["description"].str.len() < 20) | (full_df["title"].str.len() < 2))
    ].copy()
    # Preserve exact v1 deduplication parity (alignment with cached 23,189 BGE embeddings)
    full_df = full_df[full_df.groupby("_dedup_key")["_raw_cls"].transform("nunique") == 1].copy()
    full_df = (
        full_df.sort_values(by=["_io_len", "_title_len"], ascending=[False, False], kind="mergesort")
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .sort_index()
        .copy()
    )

    train_raw_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_train.csv", low_memory=False)
    train_raw_df["y_3class"] = (
        train_raw_df["problem_class"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(_RAW_TO_3CLASS)
        .astype(int)
    )
    # taco_preprocessed.csv is the exact union of train + val + test; excluding its keys
    # excludes val & test without ever touching taco_val.csv or taco_test.csv.
    prep_keys = set(
        make_dedup_key(
            pd.read_csv(DATA_PROCESSED_DIR / "taco_preprocessed.csv", usecols=["description"])[
                "description"
            ]
        )
    )
    extra_easy_df = full_df[~full_df["_dedup_key"].isin(prep_keys)].copy()
    extra_easy_train_df, _ = train_test_split(
        extra_easy_df, test_size=0.20, random_state=RANDOM_SEED
    )

    merged_df = pd.concat(
        [
            train_raw_df[["title", "description", "sample_io", "y_3class"]],
            extra_easy_train_df[["title", "description", "sample_io", "y_3class"]],
        ],
        ignore_index=True,
    )
    merged_df["y_3class"] = merged_df["y_3class"].astype(int)
    merged_df["label_name"] = merged_df["y_3class"].map(ID_TO_CLASS_NAME)
    merged_df["_dedup_key"] = make_dedup_key(merged_df["description"])
    raw_lookup = full_df.set_index("_dedup_key")[["title_raw", "description_raw"]]
    merged_df["title_raw"] = merged_df["_dedup_key"].map(raw_lookup["title_raw"])
    merged_df["description_raw"] = merged_df["_dedup_key"].map(raw_lookup["description_raw"])
    merged_df["row_idx"] = np.arange(len(merged_df), dtype=np.int32)
    merged_df["problem_id"] = merged_df["_dedup_key"].map(
        lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
    )

    # Strict 3-class dataset invariants
    if len(merged_df) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_ROWS} training rows, got {len(merged_df)}.")
    class_counts = merged_df["y_3class"].value_counts().sort_index().to_dict()
    if class_counts != {0: 7243, 1: 8000, 2: 7946}:
        raise ValueError(f"Unexpected 3-class counts: {class_counts}")

    if extract_numeric:
        num_df = extract_numeric_features(
            merged_df["title_raw"],
            merged_df["description_raw"],
            merged_df["sample_io"],
            merged_df.index,
        )
        for col in NUMERIC_FEATURES:
            merged_df[col] = num_df[col]

    X_emb = None
    if load_bge:
        if not BGE_EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(f"Cached BGE embeddings missing: {BGE_EMBEDDINGS_PATH}")
        X_emb = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
        if X_emb.shape != (len(merged_df), 768):
            raise ValueError(
                f"Cached BGE shape {X_emb.shape} does not match ({len(merged_df)}, 768)."
            )

    return merged_df, X_emb


# ---------------------------------------------------------------------------
# 1. Locked 5-Fold Split Generation, Verification & Loading (3-Class Only)
# ---------------------------------------------------------------------------
def verify_v2_folds(
    folds: np.ndarray,
    y_3class: np.ndarray | pd.Series,
    n_splits: int = N_SPLITS,
) -> pd.DataFrame:
    """Assert zero train/val overlap, full coverage, and balanced 3-class stratification.

    Returns ``dist_3`` DataFrame showing per-fold 3-class counts.
    """
    folds_arr = np.asarray(folds)
    y3 = np.asarray(y_3class, dtype=int)

    n = len(y3)
    if folds_arr.ndim != 1 or len(folds_arr) != n:
        raise ValueError(f"Expected 1D folds of length {n}, got shape {folds_arr.shape}.")
    unique_folds = sorted(np.unique(folds_arr).tolist())
    if unique_folds != list(range(n_splits)):
        raise ValueError(f"Expected fold IDs {list(range(n_splits))}, got {unique_folds}.")

    seen_val_indices: list[np.ndarray] = []
    for k in range(n_splits):
        va_idx = np.where(folds_arr == k)[0]
        tr_idx = np.where(folds_arr != k)[0]
        if len(va_idx) == 0 or len(tr_idx) == 0:
            raise AssertionError(f"Fold {k} has empty train or val split.")
        if np.intersect1d(tr_idx, va_idx).size != 0:
            raise AssertionError(f"Fold {k} has overlapping train and val indices!")
        if len(tr_idx) + len(va_idx) != n:
            raise AssertionError(f"Fold {k} does not partition all {n} rows!")
        seen_val_indices.append(va_idx)

    all_val = np.concatenate(seen_val_indices)
    if len(all_val) != n or not np.array_equal(np.sort(all_val), np.arange(n)):
        raise AssertionError("Validation folds do not form an exact disjoint cover of all rows!")

    dist_3 = pd.crosstab(
        pd.Series(folds_arr, name="fold"),
        pd.Series(y3, name="y_3class"),
        margins=True,
        margins_name="Total",
    )

    # Stratification balance assertion: every 3-class label differs by at most 1 across folds
    for c in CLASS_LABELS:
        counts_c = dist_3.loc[list(range(n_splits)), c].to_numpy()
        if int(counts_c.max() - counts_c.min()) > 1:
            raise AssertionError(f"y_3class={c} imbalanced across folds: {counts_c.tolist()}")

    dist_3.columns = [
        f"{c} ({CLASS_NAMES[c]})" if isinstance(c, (int, np.integer)) else c for c in dist_3.columns
    ]
    return dist_3


def generate_and_lock_v2_folds(
    merged_df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_SEED,
    folds_npy_path: str | Path = V2_FOLDS_NPY,
    folds_csv_path: str | Path = V2_FOLDS_CSV,
    overwrite: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate deterministic StratifiedKFold splits strictly on 3-class ``y_3class`` (0-2) and save."""
    npy_path = Path(folds_npy_path)
    csv_path = Path(folds_csv_path)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    y3 = merged_df["y_3class"].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = np.full(len(merged_df), -1, dtype=np.int32)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(merged_df)), y3)):
        folds[va_idx] = k

    dist_3 = verify_v2_folds(folds, y3, n_splits=n_splits)

    if npy_path.exists() and not overwrite:
        existing = np.load(npy_path)
        if not np.array_equal(existing, folds):
            raise FileExistsError(
                f"Locked folds file already exists with different assignments: {npy_path}. "
                "Pass overwrite=True only if intentionally regenerating."
            )
    else:
        np.save(npy_path, folds.astype(np.int32))

    folds_df = pd.DataFrame(
        {
            "row_idx": np.arange(len(merged_df), dtype=np.int32),
            "problem_id": (
                merged_df["problem_id"].to_numpy()
                if "problem_id" in merged_df.columns
                else np.arange(len(merged_df), dtype=np.int32)
            ),
            "y_3class": y3,
            "label_name": [ID_TO_CLASS_NAME[int(v)] for v in y3],
            "fold": folds,
        }
    )
    if not csv_path.exists() or overwrite:
        folds_df.to_csv(csv_path, index=False)

    return folds, dist_3


def load_v2_folds(
    expected_len: int,
    folds_path: str | Path | None = None,
) -> np.ndarray:
    """Load locked fold assignments from ``artifacts/v2_cv_folds.npy`` with strict validation."""
    path = Path(folds_path) if folds_path is not None else V2_FOLDS_NPY
    if not path.exists():
        raise FileNotFoundError(
            f"Locked v2 CV folds file not found at {path}. "
            "Run notebooks/12_v2_step1_lock_cv_harness.ipynb first."
        )
    folds = np.load(path)
    if folds.ndim != 1:
        raise ValueError(f"Expected 1D fold array in {path}, got shape {folds.shape}.")
    if len(folds) != int(expected_len):
        raise ValueError(
            f"Locked fold length mismatch: {path} has {len(folds)} rows, "
            f"but expected_len={expected_len}."
        )
    if not np.issubdtype(folds.dtype, np.integer):
        raise ValueError(f"Expected integer fold IDs in {path}, got dtype {folds.dtype}.")
    unique_folds = sorted(np.unique(folds).tolist())
    if unique_folds != list(range(N_SPLITS)):
        raise ValueError(f"Expected fold IDs {list(range(N_SPLITS))}, got {unique_folds}.")
    return folds.astype(np.int32, copy=False)


def iter_v2_folds(folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert locked fold-ID vector into a list of ``(train_idx, val_idx)`` tuples."""
    folds_arr = np.asarray(folds, dtype=np.int32)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    n = len(folds_arr)
    for k in sorted(np.unique(folds_arr).tolist()):
        va_idx = np.where(folds_arr == k)[0]
        tr_idx = np.where(folds_arr != k)[0]
        assert np.intersect1d(tr_idx, va_idx).size == 0
        assert len(tr_idx) + len(va_idx) == n
        splits.append((tr_idx, va_idx))
    return splits


# ---------------------------------------------------------------------------
# 2. Shared 3-Class Metrics & CV Aggregation
# ---------------------------------------------------------------------------
def compute_3class_metrics(
    y_true: np.ndarray | pd.Series | list[int],
    y_pred: np.ndarray | pd.Series | list[int],
) -> dict[str, float]:
    """Compute standardized 3-class metrics (Easy=0, Medium=1, Hard=2).

    Returns
    -------
    dict[str, float]
        Keys: ``macro_f1``, ``medium_f1``, ``qwk``, ``severe_err_rate``, ``accuracy``.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: y_true has {len(yt)}, y_pred has {len(yp)}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    _, _, f1_per_class, _ = precision_recall_fscore_support(
        yt, yp, labels=CLASS_LABELS, average=None, zero_division=0
    )
    macro_f1 = float(f1_score(yt, yp, labels=CLASS_LABELS, average="macro", zero_division=0))
    medium_f1 = float(f1_per_class[1])
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    severe_err_rate = float(np.mean(np.abs(yt - yp) == 2))
    accuracy = float(accuracy_score(yt, yp))

    return {
        "macro_f1": macro_f1,
        "medium_f1": medium_f1,
        "qwk": qwk,
        "severe_err_rate": severe_err_rate,
        "accuracy": accuracy,
    }


def evaluate_cv_predictions(
    y_true: np.ndarray,
    folds: np.ndarray,
    fold_train_true: list[np.ndarray],
    fold_train_preds: list[np.ndarray],
    fold_val_preds: list[np.ndarray],
) -> dict[str, Any]:
    """Aggregate standardized 5-fold CV metrics identically across every model family."""
    splits = iter_v2_folds(folds)
    if not (len(fold_train_true) == len(fold_train_preds) == len(fold_val_preds) == len(splits)):
        raise ValueError("Number of fold prediction lists must match number of CV splits.")

    y_arr = np.asarray(y_true, dtype=int)
    oof_preds = np.full(len(y_arr), -1, dtype=np.int32)
    per_fold: list[dict[str, float | int]] = []

    train_f1s, val_f1s, val_med_f1s, val_qwks, val_sevs, val_accs = [], [], [], [], [], []
    for k, (_, va_idx) in enumerate(splits):
        tr_m = compute_3class_metrics(fold_train_true[k], fold_train_preds[k])
        va_m = compute_3class_metrics(y_arr[va_idx], fold_val_preds[k])
        oof_preds[va_idx] = np.asarray(fold_val_preds[k], dtype=np.int32)

        train_f1s.append(tr_m["macro_f1"])
        val_f1s.append(va_m["macro_f1"])
        val_med_f1s.append(va_m["medium_f1"])
        val_qwks.append(va_m["qwk"])
        val_sevs.append(va_m["severe_err_rate"])
        val_accs.append(va_m["accuracy"])

        per_fold.append(
            {
                "fold": int(k),
                "train_macro_f1": tr_m["macro_f1"],
                "val_macro_f1": va_m["macro_f1"],
                "train_val_gap": tr_m["macro_f1"] - va_m["macro_f1"],
                "medium_f1": va_m["medium_f1"],
                "qwk": va_m["qwk"],
                "severe_err_rate": va_m["severe_err_rate"],
                "val_accuracy": va_m["accuracy"],
            }
        )

    assert (oof_preds >= 0).all(), "Incomplete OOF predictions."
    oof_metrics = compute_3class_metrics(y_arr, oof_preds)

    train_macro_f1 = float(np.mean(train_f1s))
    val_macro_f1 = float(np.mean(val_f1s))
    val_macro_f1_std = float(np.std(val_f1s, ddof=1))

    return {
        "train_macro_f1": train_macro_f1,
        "val_macro_f1": val_macro_f1,
        "val_macro_f1_std": val_macro_f1_std,
        "medium_f1": float(np.mean(val_med_f1s)),
        "train_val_gap": train_macro_f1 - val_macro_f1,
        "qwk": float(np.mean(val_qwks)),
        "severe_err_rate": float(np.mean(val_sevs)),
        "val_accuracy": float(np.mean(val_accs)),
        "oof_metrics": oof_metrics,
        "oof_preds": oof_preds,
        "per_fold": per_fold,
    }


# ---------------------------------------------------------------------------
# 3. Experiment Tracking & OOF Probability Logging
# ---------------------------------------------------------------------------
def log_v2_experiment(
    exp_id: str,
    branch: str,
    change_summary: str,
    train_macro_f1: float,
    val_macro_f1: float,
    val_macro_f1_std: float,
    medium_f1: float,
    qwk: float,
    severe_err_rate: float,
    oof_probs: np.ndarray,
    decision: str = "keep",
    timestamp: str | None = None,
    tracker_path: str | Path | None = None,
    oof_dir: str | Path | None = None,
    expected_len: int | None = None,
    extra_oof_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Append an experiment row to ``results/v2_experiment_tracker.csv`` and save OOF probabilities.

    Saves ``oof_probs`` (float32) to ``results/v2_oof/<exp_id>_oof.npy``.
    """
    exp_id_clean = str(exp_id).strip()
    if not exp_id_clean:
        raise ValueError("exp_id must be a non-empty string.")
    if branch not in VALID_BRANCHES:
        raise ValueError(f"branch must be one of {VALID_BRANCHES}, got {branch!r}.")
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}.")

    probs = np.asarray(oof_probs, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(
            f"oof_probs must be a 2D 3-class probability array of shape (N, 3), got {probs.shape}."
        )
    if not np.isfinite(probs).all():
        raise ValueError("oof_probs contains NaN or Inf values.")
    if expected_len is not None and probs.shape[0] != int(expected_len):
        raise ValueError(
            f"oof_probs row count ({probs.shape[0]}) != expected_len ({expected_len})."
        )

    out_oof_dir = Path(oof_dir) if oof_dir is not None else V2_OOF_DIR
    out_oof_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_oof_dir / f"{exp_id_clean}_oof.npy"
    np.save(oof_path, probs)

    if extra_oof_arrays:
        for suffix, arr in extra_oof_arrays.items():
            extra_arr = np.asarray(arr, dtype=np.float32)
            if not np.isfinite(extra_arr).all():
                raise ValueError(f"extra_oof_arrays[{suffix!r}] contains NaN or Inf values.")
            np.save(out_oof_dir / f"{exp_id_clean}_{suffix}_oof.npy", extra_arr)

    train_f1_f = float(train_macro_f1)
    val_f1_f = float(val_macro_f1)
    row = {
        "exp_id": exp_id_clean,
        "branch": branch,
        "change_summary": str(change_summary).strip(),
        "train_macro_f1": round(train_f1_f, 6),
        "val_macro_f1": round(val_f1_f, 6),
        "val_macro_f1_std": round(float(val_macro_f1_std), 6),
        "medium_f1": round(float(medium_f1), 6),
        "train_val_gap": round(train_f1_f - val_f1_f, 6),
        "qwk": round(float(qwk), 6),
        "severe_err_rate": round(float(severe_err_rate), 6),
        "decision": decision,
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
    }

    csv_path = Path(tracker_path) if tracker_path is not None else V2_TRACKER_CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRACKER_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return {**row, "oof_path": str(oof_path), "tracker_path": str(csv_path)}


# ---------------------------------------------------------------------------
# 4. Shared Ordinal & Formatting Utilities (3-Class: Easy=0, Medium=1, Hard=2)
# ---------------------------------------------------------------------------
def enforce_ordinal_monotonicity(
    p1: np.ndarray, p2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce 0 <= p2 <= p1 <= 1 via L2-optimal 2-point isotonic projection (PAV)."""
    p1_c = np.clip(np.asarray(p1, dtype=np.float64), 0.0, 1.0).copy()
    p2_c = np.clip(np.asarray(p2, dtype=np.float64), 0.0, 1.0).copy()
    viol = p2_c > p1_c
    if np.any(viol):
        mid = 0.5 * (p1_c[viol] + p2_c[viol])
        p1_c[viol] = mid
        p2_c[viol] = mid
    return p1_c, p2_c


def combine_ordinal_probas(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Convert cumulative probabilities P(y>=1), P(y>=2) into renormalized 3-class probabilities."""
    p_easy = np.clip(1.0 - p1, 0.0, 1.0)
    p_med = np.maximum(0.0, p1 - p2)
    p_hard = np.clip(p2, 0.0, 1.0)
    probs = np.column_stack([p_easy, p_med, p_hard])
    row_sums = probs.sum(axis=1, keepdims=True)
    return probs / np.maximum(row_sums, 1e-12)


def predict_ordinal_cutoffs(p1: np.ndarray, p2: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Ordinal decision rule: Hard if p2 >= t2, else Medium if p1 >= t1, else Easy."""
    return np.where(p2 >= t2, 2, np.where(p1 >= t1, 1, 0))


def fast_macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact 3-class Macro F1 via confusion-matrix counts (fast for nested-CV grid search)."""
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1s.mean())


def tune_ordinal_cutoffs_grid(
    p1_oof: np.ndarray,
    p2_oof: np.ndarray,
    y_true: np.ndarray,
    t1_grid: np.ndarray,
    t2_grid: np.ndarray,
) -> tuple[float, float, float]:
    """Find (t1, t2) maximizing 3-class Macro F1 on out-of-fold predictions."""
    best_f1 = -1.0
    best_t1, best_t2 = 0.50, 0.50
    for t1 in t1_grid:
        for t2 in t2_grid:
            preds = predict_ordinal_cutoffs(p1_oof, p2_oof, float(t1), float(t2))
            score = fast_macro_f1_3class(y_true, preds)
            if score > best_f1:
                best_f1 = score
                best_t1, best_t2 = float(t1), float(t2)
    return best_t1, best_t2, best_f1


def format_markdown_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Render standardized Markdown table for v2 experiment comparisons."""
    header = (
        "| Branch | Train Macro F1 | Val Macro F1 | Medium F1 | "
        "Train–Val Gap | QWK | Severe Err % |"
    )
    sep = "| --- | ---: | :---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in rows:
        label = r.get("label", f"{r['branch']} ({r['exp_id']})")
        val_str = f"{r['val_macro_f1']:.4f} ± {r['val_macro_f1_std']:.4f}"
        lines.append(
            f"| {label} | {r['train_macro_f1']:.4f} | {val_str} | "
            f"{r['medium_f1']:.4f} | {r['train_val_gap']:.4f} | "
            f"{r['qwk']:.4f} | {r['severe_err_rate'] * 100.0:.2f}% |"
        )
    return "\n".join(lines)
