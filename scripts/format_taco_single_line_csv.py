"""Build a clean 5-column, 1-physical-line-per-row TACO CSV matching problems_data.csv.

Output schema (strictly 5 columns, 1 physical line per record):
    title,description,sample_io,problem_class,problem_score

All data comes directly from the real BAAI/TACO dataset and its real platform sources:
- `title`         : Official problem title from Codeforces/AtCoder/CodeChef APIs (cached in
                    `data/raw/official_title_cache.json`), Kattis `data/problems_data.csv`,
                    `BAAI-TACO.name`, URL title slug (GeeksforGeeks/LeetCode/HackerRank),
                    Codewars `# Heading` / `fn_name`, or a concise task phrase extracted
                    directly from the real problem description when no official title exists.
- `description`   : Real `question_clean` text with boilerplate translation banners and
                    redundant example/note tails stripped, flattened to 1 line, and capped
                    cleanly on word boundaries (`--max-desc-chars`, default 600).
- `sample_io`     : Up to 2 compact `{"input": ..., "output": ...}` pairs extracted from
                    `BAAI-TACO.input_output` as single-line JSON (matching `problems_data.csv`).
- `problem_class` : Lowercase TACO difficulty (`easy`, `medium`, `medium_hard`, `hard`, `very_hard`).
- `problem_score` : Ordinal numeric difficulty score (`difficulty_label`: 0..4).
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from datasets import load_from_disk

# TACO test cases can include huge integers (>4300 digits) inside JSON
sys.set_int_max_str_digits(0)
csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)

COLUMNS = [
    "title",
    "description",
    "sample_io",
    "problem_class",
    "problem_score",
]

WHITESPACE_RE = re.compile(r"[\s\u0085\u2028\u2029]+")
LINEBREAK_RE = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
MD_HEADING_RE = re.compile(r"^\s*#{1,3}\s+([^\n#]{3,90})")
LETTER_PREFIX_RE = re.compile(r"^[A-Z]\d?\s*[\.\-:]\s+")
GENERIC_HE_NAME_RE = re.compile(r"^(?:problem|question|task|challenge|test|contest|q|p)[-_\s]*\d+(?:[-_\s]+\d+)*$", re.IGNORECASE)
HE_CONTEST_SUFFIX_RE = re.compile(r"[-_](?:(?:jan|feb|mar|march|apr|april|may|jun|june|jul|july|aug|sep|oct|nov|dec)[a-z]*[-_]?(?:easy|circuits|clash|hiring)?|\d+)$", re.IGNORECASE)

BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:"
    r"#{1,4}\s*read\s+problems?\s+statements?\s+in\s+[^.!?\n]+(?:as\s+well)?\.?\s*|"
    r"read\s+problems?\s+statements?\s+in\s+[^.!?\n]+(?:as\s+well)?\.?\s*|"
    r"all\s+submissions\s+for\s+this\s+problem\s+are\s+available\.?\s*|"
    r"view\s+\w+\s+translation\.?\s*|"
    r"this\s+is\s+an?\s+interactive\s+problem\.?\s*|"
    r"this\s+is\s+the\s+(?:easy|hard|first|second)\s+version\s+of\s+the\s+problem\.?\s*|"
    r"note\s+that\s+this\s+is\s+the\s+(?:first|second|easy|hard)[^.!?]*\.?\s*|"
    r"note\s+that\s+the\s+only\s+difference[^.!?]*\.?\s*|"
    r"#{1,4}\s*(?:task|description|instructions|problem\s+statement|story|background|overview|challenge|introduction|kata)\s*:?\s*|"
    r"(?:task|description|problem\s+statement)\s*:\s*"
    r")+",
    flags=re.IGNORECASE,
)

REDUNDANT_TAIL_RE = re.compile(
    r"\s*(?:-----\s*(?:Examples?|Sample\s+Input|Note|Explanation)\s*-----"
    r"|(?:\bExample\s*1\s*:|\bSample\s+Input\s*1?\s*:|\bExamples\s+Input\b|\bHacks\s+To\s+hack\b)).*$",
    flags=re.IGNORECASE,
)

GLUED_PUNCT_RE = re.compile(r"([.!?])([A-Z][a-z])")
GLUED_PAREN_RE = re.compile(r"([)\]])([A-Za-z]{2,})")
GLUED_MODULO_RE = re.compile(r"\b(modulo|mod)(\d+)", flags=re.IGNORECASE)
GLUED_HEADER_RE = re.compile(
    r"([a-z]{3,})(The|This|There|These|Each|Every|You|Your|Given|Print|Output|Input|"
    r"Find|For|If|In|On|We|Let|It|Here|Write|Return|Determine|Calculate|Count|Consider|"
    r"Suppose|Constraints|Note|Example|Sample)\b"
)

TASK_SENT_RE = re.compile(
    r"(?:your\s+task\s+is\s+to|you\s+(?:are\s+to|need\s+to|have\s+to|must)|"
    r"write\s+a\s+(?:program|function)\s+(?:that|to)|"
    r"(?:please\s+)?(?:find|determine|calculate|compute|count|check|return|minimize|maximize)\s+"
    r"(?:the|if|whether|how\s+many|all|a|an|minimum|maximum))\s+([^.!?\n]{10,110})",
    flags=re.IGNORECASE,
)

GENERIC_HEADINGS = {
    "task",
    "description",
    "instructions",
    "story",
    "challenge",
    "problem",
    "problem statement",
    "introduction",
    "background",
    "overview",
    "note",
    "notes",
    "kata",
    "details",
    "summary",
    "objective",
    "goal",
    "rules",
    "about",
    "example",
    "examples",
}

GENERIC_FN_NAMES = {
    "f",
    "g",
    "h",
    "x",
    "fn",
    "sc",
    "sol",
    "solve",
    "solution",
    "main",
    "run",
    "calc",
    "func",
    "function",
    "test",
    "answer",
    "ans",
    "total",
    "find",
    "add",
    "diff",
    "game",
    "check",
    "count",
    "get",
    "process",
    "compute",
    "result",
    "work",
    "play",
    "go",
    "do",
    "eval",
}

TRAILING_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "from",
    "with",
    "after",
    "before",
    "between",
    "where",
    "that",
    "which",
    "whose",
    "who",
    "and",
    "or",
    "if",
    "as",
    "is",
    "are",
    "be",
    "into",
    "onto",
    "such",
    "all",
    "each",
    "every",
    "its",
    "his",
    "her",
    "their",
    "your",
    "our",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export TACO combined clean data to the 5-column problems_data.csv structure."
    )
    parser.add_argument(
        "--raw-train",
        type=Path,
        default=Path("data/raw/taco_raw_train.csv"),
        help="Path to raw train CSV (default: data/raw/taco_raw_train.csv).",
    )
    parser.add_argument(
        "--raw-test",
        type=Path,
        default=Path("data/raw/taco_raw_test.csv"),
        help="Path to raw test CSV (default: data/raw/taco_raw_test.csv).",
    )
    parser.add_argument(
        "--taco-dir",
        type=Path,
        default=Path("data/BAAI-TACO"),
        help="Path to local HuggingFace BAAI-TACO dataset (default: data/BAAI-TACO).",
    )
    parser.add_argument(
        "--kattis-csv",
        type=Path,
        default=Path("data/problems_data.csv"),
        help="Kattis problems_data.csv for exact Kattis title lookup.",
    )
    parser.add_argument(
        "--title-cache",
        type=Path,
        default=Path("data/raw/official_title_cache.json"),
        help="JSON cache of official Codeforces/AtCoder/CodeChef problem titles.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/taco_clean_combined.csv"),
        help="Output CSV path (default: data/processed/taco_clean_combined.csv).",
    )
    parser.add_argument(
        "--max-title-chars",
        type=int,
        default=75,
        help="Maximum characters for title (default: 75).",
    )
    parser.add_argument(
        "--max-desc-chars",
        type=int,
        default=2000,
        help="Maximum characters for description text (default: 2000, <=0 disables truncation).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2,
        help="Maximum sample I/O pairs per row (default: 2).",
    )
    parser.add_argument(
        "--max-io-chars",
        type=int,
        default=200,
        help="Maximum characters per individual sample input/output string (default: 200).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Arrow batch size when reading BAAI-TACO (default: 256).",
    )
    return parser.parse_args()


def clean_single_line(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return WHITESPACE_RE.sub(" ", html.unescape(str(value))).strip()


def trim_clean_phrase(text: str, max_chars: int, strip_stopwords: bool = False) -> str:
    s = clean_single_line(text).strip(" .,:;-\"'`")
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(cut) < max_chars // 2:
        cut = s[:max_chars].rstrip(" ,;:-")
    if strip_stopwords:
        words = cut.split()
        while len(words) > 3 and words[-1].lower().strip(".,;:-") in TRAILING_STOPWORDS:
            words.pop()
        cut = " ".join(words).rstrip(" ,;:-")
    return cut


def slug_to_title(slug: str) -> str:
    s = slug.strip().strip("/")
    s = re.sub(r"[-_]+", " ", s)
    s = CAMEL_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s.title() if s else ""


def strip_contest_letter_prefix(title: str) -> str:
    s = clean_single_line(title)
    # e.g. "AtCoder Beginner Contest 162 - Sum of gcd..." -> "Sum of gcd..."
    m = re.match(r"^AtCoder\s+[^-]{3,50}\s+-\s+(.+)$", s)
    if m:
        s = m.group(1).strip()
    # e.g. "A. Attention" or "D - Empty Intersection" -> "Attention", "Empty Intersection"
    stripped = LETTER_PREFIX_RE.sub("", s).strip()
    return stripped if len(stripped) >= 2 else s


def extract_title_from_description(question_clean: str, max_chars: int) -> str:
    """Derive a concise, understandable title directly from the real problem description."""
    s = clean_single_line(question_clean)
    s = re.sub(r"\[IMAGE\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[([^\]]{1,40})\]", r"\1", s)
    s = re.sub(r"\*\*([^*]{1,80})\*\*", r"\1", s)
    s = re.sub(r"`([^`]{1,60})`", r"\1", s)
    s = BOILERPLATE_PREFIX_RE.sub("", s).strip()

    # Keep only the problem-statement portion before Input/Output/Examples
    s_main = re.split(
        r"-----\s*Input|\bInput\s+Format\b|\bInput\s*:|\bExample\s*1?\s*:|\bConstraints\b",
        s,
        maxsplit=1,
    )[0].strip()
    if len(s_main) >= 25:
        s = s_main

    # Prefer an explicit task statement ("Find ...", "Calculate ...", "Determine ...")
    phrase = ""
    m = TASK_SENT_RE.search(s)
    if m:
        candidate = m.group(0).strip()
        candidate = re.sub(
            r"^(?:your\s+task\s+is\s+to|you\s+(?:are\s+to|need\s+to|have\s+to|must)|"
            r"write\s+a\s+(?:program|function)\s+(?:that|to)|please)\s+",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        if len(candidate.split()) >= 3:
            phrase = candidate

    if not phrase:
        # Split on real sentence boundaries (avoid splitting on abbreviations like F.C. / i.e.)
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", s)
        for sent in sentences:
            sent_clean = sent.strip()
            if len(sent_clean) >= 15 and not sent_clean.lower().startswith("note "):
                phrase = sent_clean
                break
        if not phrase:
            phrase = s

    # Remove parenthetical constraints / long formulas
    phrase = re.sub(r"\([^)]{12,}\)", "", phrase)
    phrase = trim_clean_phrase(phrase, min(max_chars, 65), strip_stopwords=True)
    if phrase:
        phrase = phrase[0].upper() + phrase[1:]
    return phrase


def fix_glued_spacing(text: str) -> str:
    """Fix missing spaces caused by HTML/LaTeX stripping (e.g., InputThe, modulo998244353)."""
    s = GLUED_MODULO_RE.sub(r"\1 \2", text)
    s = GLUED_PUNCT_RE.sub(r"\1 \2", s)
    s = GLUED_PAREN_RE.sub(r"\1 \2", s)
    s = GLUED_HEADER_RE.sub(r"\1 \2", s)
    return WHITESPACE_RE.sub(" ", s).strip()


def shorten_description(text: str, max_chars: int) -> str:
    """Strip translation/boilerplate headers & example tails, fix spacing, and cap cleanly."""
    s = clean_single_line(text)
    s = fix_glued_spacing(s)
    # Strip useless translation banners ("Read problems statements in Hindi...") while keeping real text
    stripped_prefix = re.sub(
        r"^(?:(?:#{1,4}\s*)?read\s+problems?\s+statements?\s+in\s+[^.!?\n]+(?:as\s+well)?\.?\s*|"
        r"all\s+submissions\s+for\s+this\s+problem\s+are\s+available\.?\s*|"
        r"view\s+\w+\s+translation\.?\s*)+",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    if len(stripped_prefix) >= 60:
        s = stripped_prefix

    if max_chars <= 0:
        return s

    stripped = REDUNDANT_TAIL_RE.sub("", s).strip()
    if len(stripped) >= 120:
        s = stripped

    if len(s) <= max_chars:
        return s

    cut = s[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(cut) < max_chars // 2:
        cut = s[:max_chars].rstrip(" ,;:-")
    return cut + "..."


def load_kattis_title_map(kattis_csv: Path) -> dict[str, str]:
    if not kattis_csv.exists():
        return {}
    df = pd.read_csv(kattis_csv, usecols=["title", "url"])
    mapping: dict[str, str] = {}
    for title, url in zip(df["title"], df["url"]):
        if pd.notna(title) and pd.notna(url):
            mapping[str(url).strip().rstrip("/").lower()] = clean_single_line(title)
    return mapping


def load_official_title_cache(cache_path: Path) -> dict[str, dict[str, str]]:
    if not cache_path.exists():
        return {"codeforces": {}, "atcoder": {}, "codechef": {}}
    return json.loads(cache_path.read_text(encoding="utf-8"))


def derive_title(
    raw_name: object,
    source: str,
    url: str,
    fn_name: str,
    question_clean: str,
    kattis_titles: dict[str, str],
    official_cache: dict[str, dict[str, str]],
    max_title_chars: int,
) -> tuple[str, str]:
    """Return (title, provenance_tag) using real official titles first, then description."""
    src = source.strip().lower()
    url_norm = url.strip().rstrip("/")
    path_parts = [p for p in urlparse(url_norm).path.split("/") if p] if url_norm else []

    cf_map = official_cache.get("codeforces", {})
    at_map = official_cache.get("atcoder", {})
    cc_map = official_cache.get("codechef", {})

    # 1. Codeforces official title lookup
    if src == "codeforces" and path_parts:
        cf_key = ""
        if len(path_parts) >= 4 and path_parts[0] == "problemset" and path_parts[1] == "problem":
            cf_key = f"{path_parts[2]}{path_parts[3]}".upper()
        elif len(path_parts) >= 4 and path_parts[0] == "contest" and path_parts[2] == "problem":
            cf_key = f"{path_parts[1]}{path_parts[3]}".upper()
        if cf_key and cf_key in cf_map:
            return trim_clean_phrase(cf_map[cf_key], max_title_chars), "codeforces_api"

    # 2. CodeChef official title lookup
    if src == "codechef" and "problems" in path_parts:
        idx = path_parts.index("problems")
        if idx + 1 < len(path_parts):
            cc_code = path_parts[idx + 1].upper()
            if cc_code in cc_map:
                t = strip_contest_letter_prefix(cc_map[cc_code])
                return trim_clean_phrase(t, max_title_chars), "codechef_api"

    # 3. AtCoder official title lookup
    if src == "atcoder" and path_parts:
        at_id = path_parts[-1].lower()
        if at_id in at_map:
            t = strip_contest_letter_prefix(at_map[at_id])
            return trim_clean_phrase(t, max_title_chars), "atcoder_api"

    # 4. Kattis exact title from data/problems_data.csv
    if url_norm and url_norm.lower() in kattis_titles:
        return trim_clean_phrase(kattis_titles[url_norm.lower()], max_title_chars), "kattis_csv"

    # 5. Real `name` from BAAI-TACO (AtCoder / HackerEarth)
    name_str = clean_single_line(raw_name)
    if name_str and not GENERIC_HE_NAME_RE.match(name_str):
        if src == "atcoder":
            name_str = strip_contest_letter_prefix(name_str)
        elif src == "hackerearth":
            cleaned_slug = HE_CONTEST_SUFFIX_RE.sub("", name_str)
            if len(cleaned_slug) >= 3:
                name_str = cleaned_slug
            if " " not in name_str and ("-" in name_str or "_" in name_str):
                name_str = slug_to_title(name_str)
        elif " " not in name_str and ("-" in name_str or "_" in name_str):
            name_str = slug_to_title(name_str)
        if not GENERIC_HE_NAME_RE.match(name_str):
            return trim_clean_phrase(name_str, max_title_chars), "taco_name"

    # 6. Meaningful URL title slugs (GeeksforGeeks, LeetCode, HackerRank, Kattis)
    if src == "geeksforgeeks" and len(path_parts) >= 2 and path_parts[0] == "problems":
        slug = re.sub(r"\d+$", "", path_parts[1])
        title = slug_to_title(slug)
        if title:
            return trim_clean_phrase(title, max_title_chars), "url_slug"

    if src == "leetcode" and len(path_parts) >= 2 and path_parts[0] == "problems":
        title = slug_to_title(path_parts[1])
        if title:
            return trim_clean_phrase(title, max_title_chars), "url_slug"

    if src == "hackerrank" and len(path_parts) >= 2 and path_parts[0] == "challenges":
        slug = re.sub(r"(\D)(\d+)$", r"\1 \2", path_parts[1])
        title = slug_to_title(slug)
        if title:
            return trim_clean_phrase(title, max_title_chars), "url_slug"

    if src == "kattis" and len(path_parts) >= 2 and path_parts[0] == "problems":
        title = slug_to_title(path_parts[1])
        if title:
            return trim_clean_phrase(title, max_title_chars), "url_slug"

    # 7. Codewars: prefer real markdown `# Title` heading, else descriptive `fn_name`
    if src == "codewars":
        m = MD_HEADING_RE.match(question_clean or "")
        if m:
            heading = clean_single_line(m.group(1)).strip(" :#-")
            if heading and heading.lower() not in GENERIC_HEADINGS and len(heading) >= 3:
                return trim_clean_phrase(heading, max_title_chars), "codewars_heading"
        if fn_name and fn_name.strip().lower() not in GENERIC_FN_NAMES and len(fn_name.strip()) >= 4:
            title = slug_to_title(fn_name)
            if title:
                return trim_clean_phrase(title, max_title_chars), "codewars_fn_name"

    # 8. Extract meaningful concise task title directly from the real description
    desc_title = extract_title_from_description(question_clean, max_title_chars)
    if desc_title:
        return desc_title, "from_description"

    # 9. Final safety fallback (should never trigger on valid descriptions)
    if fn_name:
        return trim_clean_phrase(slug_to_title(fn_name), max_title_chars), "fn_fallback"
    return f"{src.title() or 'Problem'} Task", "fallback"


def stringify_io_item(item: object, max_chars: int) -> str:
    if item is None:
        s = ""
    elif isinstance(item, str):
        s = item
    else:
        s = json.dumps(item, ensure_ascii=False)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[\u0085\u2028\u2029]", "\n", s)
    if len(s) > max_chars:
        s = s[:max_chars] + "..."
    return s


def extract_sample_io(raw_io: object, max_samples: int, max_io_chars: int) -> str:
    if not raw_io:
        return "[]"
    try:
        io_obj = json.loads(str(raw_io))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "[]"

    if not isinstance(io_obj, dict):
        return "[]"

    inputs = io_obj.get("inputs")
    outputs = io_obj.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return "[]"

    pair_count = min(len(inputs), len(outputs))
    if pair_count == 0:
        return "[]"

    chosen: list[dict[str, str]] = []
    for i in range(pair_count):
        inp_raw = inputs[i]
        out_raw = outputs[i]
        inp_len = len(inp_raw) if isinstance(inp_raw, str) else len(json.dumps(inp_raw, ensure_ascii=False))
        out_len = len(out_raw) if isinstance(out_raw, str) else len(json.dumps(out_raw, ensure_ascii=False))
        if inp_len <= max_io_chars and out_len <= max_io_chars:
            chosen.append(
                {
                    "input": stringify_io_item(inp_raw, max_io_chars),
                    "output": stringify_io_item(out_raw, max_io_chars),
                }
            )
            if len(chosen) >= max_samples:
                break

    if not chosen:
        chosen.append(
            {
                "input": stringify_io_item(inputs[0], max_io_chars),
                "output": stringify_io_item(outputs[0], max_io_chars),
            }
        )

    return json.dumps(chosen, ensure_ascii=False)


LABEL_TO_ID = {
    "EASY": 0,
    "MEDIUM": 1,
    "MEDIUM_HARD": 2,
    "HARD": 3,
    "VERY_HARD": 4,
}
RAW_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
RAW_IMAGE_TAG_RE = re.compile(r"<image>|!\[[^\]]*\]\([^)]*\)", flags=re.IGNORECASE)
RAW_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
RAW_FRAC_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
RAW_TEXT_CMD_RE = re.compile(r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathtt|texttt|operatorname)\s*\{([^{}]*)\}")
RAW_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RAW_LATEX_RULES = [
    (re.compile(r"\\leq?(?![a-zA-Z])"), "<="),
    (re.compile(r"\\geq?(?![a-zA-Z])"), ">="),
    (re.compile(r"\\neq?(?![a-zA-Z])"), "!="),
    (re.compile(r"\\(?:cdot|times)(?![a-zA-Z])"), "*"),
    (re.compile(r"\\(?:ldots|cdots|dots)(?![a-zA-Z])"), "..."),
    (re.compile(r"\\(?:rightarrow|to|implies)(?![a-zA-Z])"), "->"),
    (re.compile(r"\\(?:leftarrow)(?![a-zA-Z])"), "<-"),
    (re.compile(r"\\in(?![a-zA-Z])"), " in "),
    (re.compile(r"\\pm(?![a-zA-Z])"), "+/-"),
    (re.compile(r"\\infty(?![a-zA-Z])"), "infinity"),
    (re.compile(r"\\(?:left|right|displaystyle|limits|quad|qquad|,|;|!)(?![a-zA-Z])"), " "),
    (re.compile(r"\\(?:bmod|pmod|mod)(?![a-zA-Z])"), " mod "),
]


def clean_raw_question(text: object) -> str:
    if pd.isna(text):
        return ""
    s = html.unescape(str(text))
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    s = RAW_CTRL_RE.sub("", s)
    s = RAW_IMAGE_TAG_RE.sub(" [IMAGE] ", s)
    s = RAW_HTML_TAG_RE.sub(" ", s)
    s = RAW_URL_RE.sub(" ", s)
    s = RAW_FRAC_RE.sub(r"(\1)/(\2)", s)
    s = RAW_TEXT_CMD_RE.sub(r"\1", s)
    for pat, repl in RAW_LATEX_RULES:
        s = pat.sub(repl, s)
    s = s.replace("$$", " ").replace("$", " ")
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in s.split("\n")]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def prepare_clean_raw_splits(raw_train_path: Path, raw_test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_train = pd.read_csv(raw_train_path, low_memory=False)
    raw_test = pd.read_csv(raw_test_path, low_memory=False)

    train_df = raw_train[raw_train["difficulty"].isin(LABEL_TO_ID)].copy()
    test_df = raw_test[raw_test["difficulty"].isin(LABEL_TO_ID)].copy()
    train_df["difficulty_label"] = train_df["difficulty"].map(LABEL_TO_ID).astype(int)
    test_df["difficulty_label"] = test_df["difficulty"].map(LABEL_TO_ID).astype(int)

    train_df["question_clean"] = train_df["question"].map(clean_raw_question)
    test_df["question_clean"] = test_df["question"].map(clean_raw_question)

    def make_key(s: pd.Series) -> pd.Series:
        return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

    train_df["_k"] = make_key(train_df["question_clean"])
    test_df["_k"] = make_key(test_df["question_clean"])

    train_df = train_df[train_df["question_clean"].str.len() >= 20].copy()
    meta_cols = ["tags", "skill_types", "time_limit", "memory_limit", "url", "date", "starter_code"]
    train_df["_comp"] = train_df[meta_cols].apply(
        lambda row: sum(pd.notna(v) and str(v).strip() not in ("", "[]", "{}") for v in row),
        axis=1,
    )
    conflict = train_df.groupby("_k")["difficulty_label"].transform("nunique") > 1
    train_df = train_df[~conflict].copy()
    train_df = (
        train_df.sort_values(by=["_comp", "source_index"], ascending=[False, True])
        .drop_duplicates(subset=["_k"], keep="first")
        .sort_values("source_index")
        .copy()
    )
    test_keys = set(test_df["_k"])
    train_df = train_df[~train_df["_k"].isin(test_keys)].drop(columns=["_k", "_comp"]).reset_index(drop=True)
    test_df = test_df.drop(columns=["_k"]).reset_index(drop=True)
    return train_df, test_df


def build_problems_style_csv(
    raw_train_path: Path,
    raw_test_path: Path,
    taco_dir: Path,
    kattis_csv: Path,
    title_cache_path: Path,
    output_path: Path,
    max_title_chars: int,
    max_desc_chars: int,
    max_samples: int,
    max_io_chars: int,
    batch_size: int,
) -> None:
    print("Loading raw TACO train/test CSVs, BAAI-TACO, and official title caches...", flush=True)
    train_df, test_df = prepare_clean_raw_splits(raw_train_path, raw_test_path)
    ds_dict = load_from_disk(str(taco_dir))
    kattis_titles = load_kattis_title_map(kattis_csv)
    official_cache = load_official_title_cache(title_cache_path)
    print(
        f"Title lookup loaded: CF={len(official_cache.get('codeforces', {})):,}, "
        f"AtCoder={len(official_cache.get('atcoder', {})):,}, "
        f"CodeChef={len(official_cache.get('codechef', {})):,}, "
        f"Kattis={len(kattis_titles):,}",
        flush=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    rows_written = 0
    provenance_counts: dict[str, int] = {}

    with tmp_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(COLUMNS)

        for split_name, df in [("train", train_df), ("test", test_df)]:
            indices = df["source_index"].astype(int).tolist()
            split_ds = ds_dict[split_name].select_columns(["name", "input_output"]).select(indices)

            total = len(df)
            print(f"Processing [{split_name}] {total:,} rows...", flush=True)

            questions = df["question_clean"].fillna("").astype(str).tolist()
            sources = df["source"].fillna("").astype(str).tolist()
            urls = df["url"].fillna("").astype(str).tolist()
            fn_names = df["fn_name"].fillna("").astype(str).tolist()
            difficulties = df["difficulty"].fillna("").astype(str).tolist()
            scores = df["difficulty_label"].astype(int).tolist()

            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch = split_ds[start:end]
                batch_names = batch["name"]
                batch_ios = batch["input_output"]

                for offset in range(end - start):
                    i = start + offset
                    desc = shorten_description(questions[i], max_desc_chars)
                    title, prov = derive_title(
                        raw_name=batch_names[offset],
                        source=sources[i],
                        url=urls[i],
                        fn_name=fn_names[i],
                        question_clean=questions[i],
                        kattis_titles=kattis_titles,
                        official_cache=official_cache,
                        max_title_chars=max_title_chars,
                    )
                    provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
                    sample_io = extract_sample_io(
                        raw_io=batch_ios[offset],
                        max_samples=max_samples,
                        max_io_chars=max_io_chars,
                    )
                    problem_class = clean_single_line(difficulties[i]).lower()
                    problem_score = scores[i]

                    writer.writerow([title, desc, sample_io, problem_class, problem_score])
                    rows_written += 1

                if end == total or (start // batch_size) % 20 == 0:
                    print(f"  [{split_name}] {end:,}/{total:,} rows", flush=True)

    tmp_path.replace(output_path)

    # Strict physical line verification
    with output_path.open("r", encoding="utf-8", newline=None) as fcheck:
        physical_lines = sum(1 for _ in fcheck)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nExported {rows_written:,} rows -> {output_path} ({size_mb:.2f} MB)")
    print(f"Physical lines in CSV: {physical_lines:,} (expected {rows_written + 1:,})")
    assert (
        physical_lines == rows_written + 1
    ), f"Unexpected embedded newline! Got {physical_lines:,} lines for {rows_written:,} rows."

    out_df = pd.read_csv(output_path, low_memory=False)
    print(f"\nVerified pandas shape: {out_df.shape}")
    assert list(out_df.columns) == COLUMNS, f"Unexpected columns: {list(out_df.columns)}"
    assert len(out_df) == rows_written

    for col in out_df.columns:
        non_null = int(out_df[col].notna().sum())
        max_len = int(out_df[col].astype("string").fillna("").str.len().max())
        has_nl = int(out_df[col].astype("string").fillna("").str.contains(LINEBREAK_RE).sum())
        assert has_nl == 0, f"Column {col} contains {has_nl} embedded line breaks!"
        print(
            f"  {col:16s} | dtype={str(out_df[col].dtype):8s} | non-null={non_null:6,}/{len(out_df):,} | max_len={max_len:6,}"
        )

    print("\nTitle provenance breakdown:")
    for k, v in sorted(provenance_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s}: {v:6,} ({v / rows_written * 100:5.1f}%)")


def main() -> None:
    args = parse_args()
    build_problems_style_csv(
        raw_train_path=args.raw_train,
        raw_test_path=args.raw_test,
        taco_dir=args.taco_dir,
        kattis_csv=args.kattis_csv,
        title_cache_path=args.title_cache,
        output_path=args.output,
        max_title_chars=args.max_title_chars,
        max_desc_chars=args.max_desc_chars,
        max_samples=args.max_samples,
        max_io_chars=args.max_io_chars,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
