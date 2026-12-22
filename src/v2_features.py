"""Shared v2 text cleaning and algorithmic domain feature extraction module.

Designed as a deterministic, zero-leakage feature pipeline shared across both
Logistic Regression and LightGBM (Steps 2, 3, and 4):

1. ``clean_text_for_tfidf(text: str) -> str``
   Strips platform and Markdown formatting shortcuts (code fences, inline
   backticks, ``-----Section-----`` headers, divider lines, Markdown headings
   and emphasis) while preserving math operators, numbers, exponents
   (``10^5``, ``1e9``), and constraint words (``not``, ``most``, ``at least``,
   ``between``).

2. ``extract_v2_domain_features(df: pd.DataFrame) -> pd.DataFrame``
   Extracts 34 non-collinear numeric/binary features strictly from raw problem
   text (prior to TF-IDF cleaning) and ``sample_io``:
   - 19 retained non-collinear v1 numeric/sample_io features + 1 density ratio
     (``desc_chars_per_word`` replacing collinear ``desc_char_count``;
     ``max_power_of_10`` superseded by modulo-free ``max_constraint_log10``)
   - 5 Algorithmic Concept ``log1p(count)`` features
   - 3 I/O Structure Cue binary flags
   - 6 Modulo-Free Constraint Magnitude & Complexity Bucket features
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.v2_cv_harness import (
    ARTIFACTS_DIR,
    _CARET_RE,
    _GE_RE,
    _GT_RE,
    _LE_RE,
    _LT_RE,
    _MOD_1E9_7_RE,
    _MOD_998_RE,
    _MOD_WORD_RE,
    _PCT_RE,
    _PROD_RE,
    _SUM_RE,
    _parse_sample_io_features,
)

# ---------------------------------------------------------------------------
# Feature Group Lists (34 non-collinear v2 domain features)
# ---------------------------------------------------------------------------
V1_RETAINED_COUNT_FEATURES = [
    "title_word_count",
    "desc_word_count",
    "desc_line_count",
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

V1_RETAINED_BINARY_FEATURES = [
    "has_mod_1e9_7",
    "has_mod_998244353",
]

V2_DENSITY_FEATURES = [
    "desc_chars_per_word",
]

V2_ALGO_FEATURES = [
    "algo_queries_ds",
    "algo_graph_tree",
    "algo_dp_prob",
    "algo_bitwise_nt",
    "algo_special",
]

V2_IO_FEATURES = [
    "io_yes_no",
    "io_float_precision",
    "io_multi_testcase",
]

V2_CONSTRAINT_FEATURES = [
    "has_parsed_constraint",
    "max_constraint_log10",
    "bound_le_1e2",
    "bound_1e3_to_1e4",
    "bound_around_1e5",
    "bound_1e9_to_1e18",
]

V2_NEW_FEATURES = (
    V2_DENSITY_FEATURES
    + V2_ALGO_FEATURES
    + V2_IO_FEATURES
    + V2_CONSTRAINT_FEATURES
)

V2_DOMAIN_FEATURES = (
    [
        "title_word_count",
        "desc_word_count",
        "desc_chars_per_word",
        "desc_line_count",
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
    + V2_ALGO_FEATURES
    + V2_IO_FEATURES
    + V2_CONSTRAINT_FEATURES
)

# Columns that are non-negative heavy-tailed counts/lengths/ratios -> log1p + StandardScaler
V2_LOG1P_FEATURES = list(V1_RETAINED_COUNT_FEATURES) + list(V2_DENSITY_FEATURES)

# Step 5A classical domain interaction features (6 candidates)
V2_STEP5_INTERACTION_FEATURES = [
    "inter_constraint_graph_tree",
    "inter_constraint_dp_prob",
    "inter_constraint_queries_ds",
    "math_symbol_density",
    "io_char_ratio",
    "has_any_mod",
]

# Non-negative heavy-tailed columns including Step 5A density feature
V2_ALL_LOG1P_FEATURES = list(V2_LOG1P_FEATURES) + ["math_symbol_density"]

# Columns that are binary flags, ratios, or already in log space (incl. -1.0 default) -> StandardScaler only
V2_SCALE_ONLY_FEATURES = [c for c in V2_DOMAIN_FEATURES if c not in V2_LOG1P_FEATURES]

# Cached artifact paths
V2_FEATURES_CSV = ARTIFACTS_DIR / "v2_train_domain_features.csv"
V2_FEATURES_NPY = ARTIFACTS_DIR / "v2_train_domain_features.npy"
V2_FEATURES_META_JSON = ARTIFACTS_DIR / "v2_train_domain_features_meta.json"
V2_FEATURES_PARQUET = ARTIFACTS_DIR / "v2_train_domain_features.parquet"

# ---------------------------------------------------------------------------
# A. Text Cleaning for TF-IDF (Formatting Shortcut Stripping)
# ---------------------------------------------------------------------------
_CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
_IMAGE_TOKEN_RE = re.compile(r"\[IMAGE\]", flags=re.IGNORECASE)

# Match actual HTML tags only (never eat math inequalities like "< n ... >")
_HTML_TAG_RE = re.compile(
    r"</?(?:p|br|div|span|pre|code|b|i|em|strong|u|s|ul|ol|li|table|tr|td|th|"
    r"thead|tbody|h[1-6]|a|img|sub|sup|hr|blockquote|font|center|small|big|"
    r"var|tt|kbd|samp|math|section|article|header|footer|dl|dt|dd|input|output)\b[^>]*>",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Only match closed Markdown URL links (never eat text after unclosed parentheses)
_MD_LINK_RE = re.compile(r"\[([^\]]{1,80})\]\((?:https?://|www\.|/|#)[^)\s]*\)")

# Preserve Python integer exponentiation (e.g. 10**5 -> 10^5) before stripping Markdown **
_PY_EXP_RE = re.compile(r"(\d+)\s*\*\*\s*(\d+)")

# Triple-backtick fences (with optional language tags) and inline backticks
_MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#.-]*")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")

# Platform section dividers (-----Input-----, ------ Constraints ------, ----- Sample Input 1 ------, etc.)
# Restricted to 4+ dashes and short header tokens so real text between two "---" dividers is never eaten.
_PLATFORM_SECTION_RE = re.compile(r"-{4,}\s*[A-Za-zА-Яа-яЁё0-9 :/_()]{1,35}\s*-{4,}")
# Repeated divider runs (---, ===, ***, ___)
_DIVIDER_DASH_RE = re.compile(r"-{3,}")
_DIVIDER_EQ_RE = re.compile(r"={3,}")
_DIVIDER_STAR_RE = re.compile(r"\*{3,}")
_DIVIDER_UNDER_RE = re.compile(r"_{3,}")

# Markdown headings & emphasis (preserve C#/F#, ASCII grids like ##63##, and math single underscores a_i)
_MD_HEADING_MULTI_RE = re.compile(r"(?:^|(?<=[\s.:;!?)\]|]))#{2,6}\s*|#{2,6}\s+(?=[A-Za-z0-9])")
_MD_HEADING_SINGLE_RE = re.compile(r"(?:^|(?<=[\s.:;!?)\]|]))#\s+(?=[A-Za-z])")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^*]+)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"__([^_]+)__")
_DOUBLE_UNDER_RE = re.compile(r"_{2,}")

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
    # Preserve exponents like 10^{5} -> 10^5 and 10^{-6} -> 10^-6
    (re.compile(r"(\d+)\s*\^\s*\{\s*([+-]?\d+)\s*\}"), r"\1^\2"),
    (re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\(?:text|textrm|textbf|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\leq?(?![a-zA-Z])"), "<="),
    (re.compile(r"\\geq?(?![a-zA-Z])"), ">="),
    (re.compile(r"\\neq?(?![a-zA-Z])"), "!="),
    (re.compile(r"\\not(?![a-zA-Z])"), "not"),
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
]

_MOD_SPACE_RE = re.compile(r"\b(modulo|mod)(\d+)", flags=re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"([.!?])([A-Z][a-z])")
_PAREN_WORD_RE = re.compile(r"([)\]])([A-Za-z]{2,})")
_GLUED_WORD_RE = re.compile(
    r"([a-z]{3,})(The|This|There|These|Each|Every|You|Your|Given|Print|Output|Input|"
    r"Find|For|If|In|On|We|Let|It|Here|Write|Return|Determine|Calculate|Count|Consider|"
    r"Suppose|Constraints|Note|Example|Sample)\b"
)


def clean_text_for_tfidf(text: object) -> str:
    """Strip platform & Markdown formatting shortcuts while keeping math & constraints.

    Deterministic, stateless function intended to run AFTER domain feature
    extraction and BEFORE word/character TF-IDF vectorization.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    if pd.isna(text):
        return ""

    s = html.unescape(str(text))
    s = _CTRL_ZW_RE.sub(" ", s)
    s = s.translate(_UNICODE_REPLACEMENTS)
    s = _IMAGE_TOKEN_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)

    # Preserve Python power notation (e.g. 10**5 -> 10^5) before stripping Markdown **
    s = _PY_EXP_RE.sub(r"\1^\2", s)

    # Strip triple-backtick code fences (with optional language tags) and inline backticks
    s = _MD_FENCE_RE.sub(" ", s)
    s = _MD_INLINE_CODE_RE.sub(r"\1", s)
    s = s.replace("`", " ")

    # Strip platform section dividers (-----Section-----) and repeated divider lines
    s = _PLATFORM_SECTION_RE.sub(" ", s)
    s = _DIVIDER_DASH_RE.sub(" ", s)
    s = _DIVIDER_EQ_RE.sub(" ", s)
    s = _DIVIDER_STAR_RE.sub(" ", s)
    s = _DIVIDER_UNDER_RE.sub(" ", s)

    # Strip Markdown headings and bold/emphasis noise while preserving math & C#/F#
    s = _MD_HEADING_MULTI_RE.sub(" ", s)
    s = _MD_HEADING_SINGLE_RE.sub(" ", s)
    s = _MD_BOLD_STAR_RE.sub(r"\1", s)
    s = _MD_BOLD_UNDER_RE.sub(r"\1", s)
    s = s.replace("**", " ")
    s = _DOUBLE_UNDER_RE.sub(" ", s)

    # Normalize LaTeX expressions while preserving math operators and exponents (10^5, 1e9)
    for pat, repl in _LATEX_CLEAN_RULES:
        s = pat.sub(repl, s)
    s = s.replace("$$", " ").replace("$", " ")
    s = _DOUBLE_UNDER_RE.sub(" ", s)

    # Clean up glued tokens produced by single-line scraping
    s = _MOD_SPACE_RE.sub(r"\1 \2", s)
    s = _SENTENCE_SPLIT_RE.sub(r"\1 \2", s)
    s = _PAREN_WORD_RE.sub(r"\1 \2", s)
    s = _GLUED_WORD_RE.sub(r"\1 \2", s)

    return _WHITESPACE_RE.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# B. Algorithmic Domain Features, I/O Cues & Modulo-Free Constraint Parser
# ---------------------------------------------------------------------------
_ALGO_REGEXES: dict[str, re.Pattern[str]] = {
    "algo_queries_ds": re.compile(
        r"\b(?:queries|query|updates?|segments?|fenwick|ranges?)\b",
        flags=re.IGNORECASE,
    ),
    "algo_graph_tree": re.compile(
        r"\b(?:trees?|graphs?|dags?|shortest\s+paths?|connected|cycles?|edges?|vert(?:ex|ices))\b",
        flags=re.IGNORECASE,
    ),
    "algo_dp_prob": re.compile(
        r"\b(?:dp|dynamic\s+programming|subsequences?|expected\s+values?|probabilit(?:y|ies)|modulo)\b",
        flags=re.IGNORECASE,
    ),
    "algo_bitwise_nt": re.compile(
        r"\b(?:bitwise|xor|gcd|primes?|divisors?|lcm)\b",
        flags=re.IGNORECASE,
    ),
    "algo_special": re.compile(
        r"\b(?:interactive|flush(?:ing|ed)?|geometr(?:y|ic)|convex|polygons?|coordinates?)\b",
        flags=re.IGNORECASE,
    ),
}

# I/O structure cues (binary)
_IO_YES_NO_RE = re.compile(
    r"(?:"
    r"\bYES\b.{0,80}\bNO\b|\bNO\b.{0,80}\bYES\b"
    r"|\bYes\b.{0,80}\bNo\b|\bNo\b.{0,80}\bYes\b"
    r"|(?:print|output|return)\s+(?:the\s+word\s+|the\s+string\s+)?[\"'`«“]?(?:YES|Yes|NO|No)[\"'`»”]?\b"
    r"|\bYES\s*/\s*NO\b|\bYes\s*/\s*No\b"
    r")"
)
_IO_FLOAT_PREC_RE = re.compile(
    r"(?:"
    r"10\s*(?:\^|\*\*)\s*\{?\s*[-−–]\s*\d+\s*\}?"
    r"|\b\d+(?:\.\d+)?[eE][-−–]\d+\b"
    r"|absolute\s+or\s+relative\s+error"
    r"|relative\s+or\s+absolute\s+error"
    r"|decimal\s+places"
    r"|rounded\s+to\s+\d+\s+decimal"
    r")",
    flags=re.IGNORECASE,
)
_IO_MULTI_TC_RE = re.compile(
    r"(?:"
    r"\bnumber\s+of\s+test\s*cases\b"
    r"|\bfirst\s+line\s+(?:of\s+(?:the\s+)?input\s+)?contains\s+(?:an?\s+|one\s+|a\s+single\s+)?integer\s+[\$`_\s]*[tT]\b"
    r"|\b(?:for\s+)?each\s+test\s*case\b"
    r"|\b[tT]\s+test\s*cases\b"
    r")",
    flags=re.IGNORECASE,
)

# Modulo constants & negative precision exponents stripped before constraint parsing
_MOD_STRIP_RE = re.compile(
    r"(?:"
    r"(?:modulo|mod)\s+(?:10\s*(?:\^|\*\*)\s*\{?\s*\d+\s*\}?(?:\s*[+-]\s*\d+)?|\d[\d,\s]*\d|\d+)"
    r"|10\s*(?:\^|\*\*)\s*\{?\s*9\s*\}?\s*\+\s*(?:7|9)"
    r"|1[,\s]?000[,\s]?000[,\s]?00[79]"
    r"|998[,\s]?244[,\s]?353"
    r")",
    flags=re.IGNORECASE,
)
_NEG_EXP_STRIP_RE = re.compile(
    r"10\s*(?:\^|\*\*)\s*\{?\s*[-−–]\s*\d+\s*\}?|\b\d+(?:\.\d+)?[eE][-−–]\d+\b"
)

# Scientific / power-of-10 bounds (e.g. 10^5, 10^{9}, 2 * 10^5, 5 \cdot 10^5, 1e9, 2e5)
_SCI_BOUND_RE = re.compile(
    r"(?:(?P<coeff>\d+(?:\.\d+)?)\s*(?:\*|×|·|\\times|\\cdot)\s*)?"
    r"10\s*(?:\^|\*\*)\s*\{?\s*\+?(?P<exp>\d{1,2})\s*\}?"
    r"|(?<![a-zA-Z0-9_.])(?P<ecoeff>\d+(?:\.\d+)?)[eE]\+?(?P<eexp>\d{1,2})\b"
)

# Raw integer bounds inside explicit constraint expressions (e.g. <= 200000, at most 1000)
_CTX_INT_RE = re.compile(
    r"(?:<=|≤|\\leq?(?![a-zA-Z])|(?<![<=])<(?![=])"
    r"|\bat\s+most\b|\bup\s+to\b|\bnot\s+exceed(?:ing)?\b"
    r"|\bless\s+than(?:\s+or\s+equal\s+to)?\b"
    r"|\bbetween\s+-?\d+\s+and\b|\bfrom\s+-?\d+\s+to\b)"
    r"\s*(?:\$|`|\()?\s*(?P<num>\d{1,3}(?:[,\s]\d{3})+|\d{2,19})"
    r"(?!\s*(?:\^|\*\*|[eE][+-]?\d|\.))"
    r"(?!\s*(?:%|percent|seconds?|sec\b|ms\b|mb\b|kb\b|gb\b|bits?|bytes?))",
    flags=re.IGNORECASE,
)

# Power-of-2 bounds inside constraint context (e.g. <= 2^{31}, <= 2^20)
_CTX_POW2_RE = re.compile(
    r"(?:<=|≤|\\leq?(?![a-zA-Z])|<|\bat\s+most\b|\bup\s+to\b|\bless\s+than(?:\s+or\s+equal\s+to)?\b)"
    r"\s*(?:\$|`|\()?\s*2\s*(?:\^|\*\*)\s*\{?\s*(?P<p2>\d{1,2})\s*\}?",
    flags=re.IGNORECASE,
)


def parse_max_constraint_log10(text: str) -> float:
    """Parse log10 of the largest numeric constraint bound, ignoring modulo constants.

    Handles ``10^k``, ``10^{k}``, ``10**k``, ``c * 10^k``, ``1eK``, ``2^p``, and
    raw integers in constraint expressions (e.g., ``<= 200000``, ``at most 500``).
    Returns ``-1.0`` when no constraint bound is found; caps extreme values at ``20.0``.
    """
    if not text:
        return -1.0

    s = _MOD_STRIP_RE.sub(" ", text)
    s = _NEG_EXP_STRIP_RE.sub(" ", s)

    max_log10 = -1.0

    for m in _SCI_BOUND_RE.finditer(s):
        if m.group("exp") is not None:
            exp = int(m.group("exp"))
            coeff = float(m.group("coeff")) if m.group("coeff") else 1.0
        else:
            exp = int(m.group("eexp"))
            coeff = float(m.group("ecoeff")) if m.group("ecoeff") else 1.0
        if exp < 1 or exp > 20 or coeff <= 0.0:
            continue
        val_log10 = math.log10(coeff) + exp
        if val_log10 > max_log10:
            max_log10 = val_log10

    for m in _CTX_INT_RE.finditer(s):
        raw_num = re.sub(r"[,\s]", "", m.group("num"))
        if not raw_num.isdigit():
            continue
        val = int(raw_num)
        if val <= 1:
            continue
        val_log10 = math.log10(val)
        if val_log10 <= 20.0 and val_log10 > max_log10:
            max_log10 = val_log10

    for m in _CTX_POW2_RE.finditer(s):
        p2 = int(m.group("p2"))
        if 2 <= p2 <= 64:
            val_log10 = p2 * math.log10(2.0)
            if val_log10 > max_log10:
                max_log10 = val_log10

    return float(min(max_log10, 20.0)) if max_log10 >= 0.0 else -1.0


def extract_v2_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract all 34 non-collinear v2 domain features from raw problem text & sample_io.

    Reads ``title_raw`` (falling back to ``title``), ``description_raw`` (falling
    back to ``description``), and ``sample_io`` (optional, defaulting to empty).
    Always extracts from raw text BEFORE ``clean_text_for_tfidf`` strips formatting.
    """
    title_col = "title_raw" if "title_raw" in df.columns else "title"
    desc_col = "description_raw" if "description_raw" in df.columns else "description"

    titles = df[title_col].fillna("").astype(str) if title_col in df.columns else pd.Series("", index=df.index)
    descs = df[desc_col].fillna("").astype(str) if desc_col in df.columns else pd.Series("", index=df.index)
    sample_ios = df["sample_io"] if "sample_io" in df.columns else pd.Series("", index=df.index)

    records: list[dict[str, float]] = []
    for t_raw, d_raw, sio in zip(titles, descs, sample_ios):
        n_s, a_ic, a_oc, a_il, a_ol = _parse_sample_io_features(sio)
        title_wc = len(t_raw.split())
        desc_wc = len(d_raw.split())
        desc_cc = len(d_raw)
        desc_cpw = float(desc_cc) / float(max(desc_wc, 1))

        combined = f"{t_raw} {d_raw}" if t_raw else d_raw

        max_c_log10 = parse_max_constraint_log10(d_raw)
        has_c = 1.0 if max_c_log10 >= 0.0 else 0.0
        eps = 1e-9
        b_le_1e2 = 1.0 if (has_c and max_c_log10 <= 2.0 + eps) else 0.0
        b_1e3_1e4 = 1.0 if (has_c and (2.0 + eps) < max_c_log10 <= 4.0 + eps) else 0.0
        b_1e5 = 1.0 if (has_c and (4.0 + eps) < max_c_log10 <= 6.0 + eps) else 0.0
        b_1e9_1e18 = 1.0 if (has_c and max_c_log10 >= 9.0 - eps) else 0.0

        rec: dict[str, float] = {
            # Retained non-collinear v1 numeric & sample_io features (19) + density ratio (1)
            "title_word_count": float(title_wc),
            "desc_word_count": float(desc_wc),
            "desc_chars_per_word": desc_cpw,
            "desc_line_count": float(d_raw.count("\n") + d_raw.count("\\n") + 1),
            "has_mod_1e9_7": float(bool(_MOD_1E9_7_RE.search(d_raw))),
            "has_mod_998244353": float(bool(_MOD_998_RE.search(d_raw))),
            "mod_word_count": float(len(_MOD_WORD_RE.findall(d_raw))),
            "count_le": float(len(_LE_RE.findall(d_raw))),
            "count_ge": float(len(_GE_RE.findall(d_raw))),
            "count_lt": float(len(_LT_RE.findall(d_raw))),
            "count_gt": float(len(_GT_RE.findall(d_raw))),
            "count_caret": float(len(_CARET_RE.findall(d_raw))),
            "count_percent": float(len(_PCT_RE.findall(d_raw))),
            "count_sum": float(len(_SUM_RE.findall(d_raw))),
            "count_prod": float(len(_PROD_RE.findall(d_raw))),
            "num_samples": float(n_s),
            "avg_input_chars": float(a_ic),
            "avg_output_chars": float(a_oc),
            "avg_input_lines": float(a_il),
            "avg_output_lines": float(a_ol),
            # Algorithmic concept intensity: log1p(count) (5)
            "algo_queries_ds": math.log1p(len(_ALGO_REGEXES["algo_queries_ds"].findall(combined))),
            "algo_graph_tree": math.log1p(len(_ALGO_REGEXES["algo_graph_tree"].findall(combined))),
            "algo_dp_prob": math.log1p(len(_ALGO_REGEXES["algo_dp_prob"].findall(combined))),
            "algo_bitwise_nt": math.log1p(len(_ALGO_REGEXES["algo_bitwise_nt"].findall(combined))),
            "algo_special": math.log1p(len(_ALGO_REGEXES["algo_special"].findall(combined))),
            # I/O structure cues (3)
            "io_yes_no": float(bool(_IO_YES_NO_RE.search(d_raw))),
            "io_float_precision": float(bool(_IO_FLOAT_PREC_RE.search(d_raw))),
            "io_multi_testcase": float(bool(_IO_MULTI_TC_RE.search(d_raw))),
            # Modulo-free constraint magnitude & explicit buckets (6)
            "has_parsed_constraint": has_c,
            "max_constraint_log10": max_c_log10,
            "bound_le_1e2": b_le_1e2,
            "bound_1e3_to_1e4": b_1e3_1e4,
            "bound_around_1e5": b_1e5,
            "bound_1e9_to_1e18": b_1e9_1e18,
        }
        records.append(rec)

    feat_df = pd.DataFrame(records, index=df.index)[V2_DOMAIN_FEATURES].astype(np.float64)
    if not np.isfinite(feat_df.to_numpy()).all():
        raise ValueError("extract_v2_domain_features produced NaN or Inf values!")
    return feat_df


def add_v2_step5_interactions(
    feat_df: pd.DataFrame,
    corr_threshold: float = 0.95,
) -> tuple[pd.DataFrame, dict]:
    """Compute the 6 Step 5A domain interaction features, assert finiteness, and filter |corr| > threshold.

    Only new interaction columns are eligible for dropping if they exceed ``corr_threshold``
    with any existing feature or previously kept interaction feature.
    """
    existing_cols = list(feat_df.columns)
    base_df = feat_df[existing_cols].astype(np.float64).copy()

    candidates: dict[str, np.ndarray] = {
        "inter_constraint_graph_tree": (
            base_df["max_constraint_log10"].to_numpy() * base_df["algo_graph_tree"].to_numpy()
        ),
        "inter_constraint_dp_prob": (
            base_df["max_constraint_log10"].to_numpy() * base_df["algo_dp_prob"].to_numpy()
        ),
        "inter_constraint_queries_ds": (
            base_df["max_constraint_log10"].to_numpy() * base_df["algo_queries_ds"].to_numpy()
        ),
        "math_symbol_density": (
            base_df["count_le"].to_numpy()
            + base_df["count_ge"].to_numpy()
            + base_df["count_lt"].to_numpy()
            + base_df["count_gt"].to_numpy()
            + base_df["count_caret"].to_numpy()
        )
        / np.maximum(base_df["desc_word_count"].to_numpy(), 1.0),
        "io_char_ratio": (
            np.log1p(np.maximum(base_df["avg_input_chars"].to_numpy(), 0.0))
            - np.log1p(np.maximum(base_df["avg_output_chars"].to_numpy(), 0.0))
        ),
        "has_any_mod": np.maximum(
            base_df["has_mod_1e9_7"].to_numpy(),
            base_df["has_mod_998244353"].to_numpy(),
        ),
    }

    cand_df = pd.DataFrame(candidates, index=base_df.index, dtype=np.float64)
    if not np.isfinite(cand_df.to_numpy()).all():
        raise AssertionError("Step 5A interaction features contain NaN or Inf values!")

    kept: list[str] = []
    dropped: list[dict] = []
    max_corr_info: dict[str, dict] = {}

    out_df = base_df.copy()
    for col in V2_STEP5_INTERACTION_FEATURES:
        s_new = cand_df[col]
        corrs = out_df.apply(lambda s: abs(float(s.corr(s_new))) if s.std() > 0 and s_new.std() > 0 else 0.0)
        top_col = str(corrs.idxmax())
        top_val = float(corrs.loc[top_col])
        max_corr_info[col] = {"max_abs_corr": round(top_val, 6), "most_correlated_with": top_col}
        if top_val > corr_threshold:
            dropped.append(
                {
                    "feature": col,
                    "max_abs_corr": round(top_val, 6),
                    "most_correlated_with": top_col,
                }
            )
        else:
            out_df[col] = s_new
            kept.append(col)

    ok, flagged = check_feature_quality(out_df, corr_threshold=corr_threshold)
    assert ok, "Feature quality check failed!"
    assert len(flagged) == 0, f"Unexpected pairs with |corr| > {corr_threshold}: {flagged}"

    audit = {
        "n_base_features": len(existing_cols),
        "n_candidates": len(V2_STEP5_INTERACTION_FEATURES),
        "kept_interactions": kept,
        "dropped_interactions": dropped,
        "n_final_features": int(out_df.shape[1]),
        "corr_threshold": float(corr_threshold),
        "max_corr_by_candidate": max_corr_info,
        "flagged_pairs_after_filter": flagged,
    }
    return out_df, audit


# ---------------------------------------------------------------------------
# C. Leak-Free Preprocessing, Quality Checks & Artifact Caching Helpers
# ---------------------------------------------------------------------------
def build_v2_numeric_linear_pipeline(
    feature_names: Sequence[str] = V2_DOMAIN_FEATURES,
) -> ColumnTransformer:
    """Build leak-free numeric scaler for LR/SVM/MLP (fit strictly inside each CV fold).

    Applies ``median -> log1p -> StandardScaler`` strictly to non-negative
    heavy-tailed count/length columns, and ``median -> StandardScaler`` to
    binary flags, ratios, and already-log features (such as
    ``max_constraint_log10``, whose default ``-1.0`` would cause ``log1p(-1)= -inf``).
    """
    log1p_cols = [c for c in feature_names if c in V2_ALL_LOG1P_FEATURES]
    scale_only_cols = [c for c in feature_names if c not in V2_ALL_LOG1P_FEATURES]

    transformers = []
    if log1p_cols:
        transformers.append(
            (
                "log1p_scale",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                log1p_cols,
            )
        )
    if scale_only_cols:
        transformers.append(
            (
                "scale_only",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                scale_only_cols,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def check_feature_quality(
    feat_df: pd.DataFrame,
    corr_threshold: float = 0.95,
) -> tuple[bool, list[tuple[str, str, float]]]:
    """Assert zero NaN/Inf values and detect any feature pair with |corr| > threshold."""
    arr = feat_df.to_numpy(dtype=np.float64)
    if np.isnan(arr).any():
        raise AssertionError(f"Found {int(np.isnan(arr).sum())} NaN values in feature matrix!")
    if np.isinf(arr).any():
        raise AssertionError(f"Found {int(np.isinf(arr).sum())} Inf values in feature matrix!")

    corr = feat_df.corr().abs()
    cols = list(feat_df.columns)
    flagged: list[tuple[str, str, float]] = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            val = float(corr.loc[c1, c2])
            if np.isfinite(val) and val > corr_threshold:
                flagged.append((c1, c2, val))
    flagged.sort(key=lambda x: x[2], reverse=True)
    return True, flagged


def save_v2_cached_features(
    merged_df: pd.DataFrame,
    title_clean: pd.Series,
    desc_clean: pd.Series,
    feat_df: pd.DataFrame,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> dict[str, str]:
    """Save cleaned text and v2 domain features deterministically for Steps 3 and 4.

    Writes ``v2_train_domain_features.parquet`` if pyarrow/fastparquet is
    available; always writes ``v2_train_domain_features.npy`` (float32 feature
    matrix), ``v2_train_domain_features.csv`` (row_idx, problem_id, cleaned text
    + all domain features), and ``v2_train_domain_features_meta.json`` (schema
    and column metadata) so downstream steps load them identically.
    """
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = list(feat_df.columns)
    check_feature_quality(feat_df)

    full_out = pd.DataFrame(
        {
            "row_idx": merged_df["row_idx"].to_numpy(dtype=np.int32),
            "problem_id": merged_df["problem_id"].to_numpy(),
            "y_3class": merged_df["y_3class"].to_numpy(dtype=np.int32),
            "title_clean_v2": title_clean.to_numpy(),
            "description_clean_v2": desc_clean.to_numpy(),
        },
        index=merged_df.index,
    )
    for col in feature_cols:
        full_out[col] = feat_df[col].to_numpy(dtype=np.float64)

    saved: dict[str, str] = {}

    csv_path = out_dir / "v2_train_domain_features.csv"
    full_out.to_csv(csv_path, index=False)
    saved["csv"] = str(csv_path)

    npy_path = out_dir / "v2_train_domain_features.npy"
    np.save(npy_path, feat_df.to_numpy(dtype=np.float32))
    saved["npy"] = str(npy_path)

    parquet_path = out_dir / "v2_train_domain_features.parquet"
    try:
        full_out.to_parquet(parquet_path, index=False)
        saved["parquet"] = str(parquet_path)
    except Exception:
        pass

    meta_path = out_dir / "v2_train_domain_features_meta.json"
    meta = {
        "n_rows": int(len(full_out)),
        "n_features": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "log1p_columns": [c for c in feature_cols if c in V2_LOG1P_FEATURES],
        "scale_only_columns": [c for c in feature_cols if c not in V2_LOG1P_FEATURES],
        "text_columns": ["title_clean_v2", "description_clean_v2"],
        "files": {k: Path(v).name for k, v in saved.items()},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    saved["meta"] = str(meta_path)
    return saved


def load_v2_cached_features(
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> tuple[pd.DataFrame, list[str]]:
    """Load cached cleaned text and v2 domain features saved by Step 2."""
    in_dir = Path(artifacts_dir)
    meta_path = in_dir / "v2_train_domain_features_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Cached v2 feature metadata not found: {meta_path}. "
            "Run notebooks/13_v2_step2_clean_and_domain_features.ipynb first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = list(meta["feature_columns"])

    parquet_path = in_dir / "v2_train_domain_features.parquet"
    csv_path = in_dir / "v2_train_domain_features.csv"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path, keep_default_na=False)
        for col in feature_cols:
            df[col] = df[col].astype(np.float64)
        df["row_idx"] = df["row_idx"].astype(np.int32)
        df["y_3class"] = df["y_3class"].astype(np.int32)
    else:
        raise FileNotFoundError(f"Neither parquet nor csv feature cache found in {in_dir}")

    return df, feature_cols
