"""Download, map, deduplicate, and verify a 45-problem presentation demo CSV
directly from Hugging Face `livecodebench/code_generation_lite` (test6.jsonl).

Every row in the output CSV comes strictly from the official LiveCodeBench
`test6.jsonl` file (no synthetic or mock records). Text cleaning and JSON
`sample_io` formatting mirror the project's exact E1 primitives from
`scripts/augment_taco_balanced.py` and `scripts/format_taco_single_line_csv.py`
so the output matches the schema and dtypes expected by the project's TF-IDF
vectorizer and 3-class models.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

REPO_ID = "livecodebench/code_generation_lite"
SOURCE_FILE = "test6.jsonl"
SOURCE_RAW_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{SOURCE_FILE}"
SOURCE_BLOB_URL = f"https://huggingface.co/datasets/{REPO_ID}/blob/main/{SOURCE_FILE}"

# Matches the 3-class models (`results/e3_logistic_regression_3class_balanced`
# and `results/e4_svm_3class_balanced`), whose `.classes_` are [0, 1, 2].
CLASS_TO_SCORE_3CLASS = {
    "easy": 0,
    "medium": 1,
    "hard": 2,
}
EXPECTED_COLUMNS = ["title", "description", "sample_io", "problem_class", "problem_score"]

# Exact E1 cleaning primitives (matching scripts/augment_taco_balanced.py & format_taco_single_line_csv.py)
HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]{1,80})\]\([^)]*\)?")
MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#-]*")
MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
MD_CODE_RE = re.compile(r"`([^`]+)`")
MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
IMAGE_TOKEN_RE = re.compile(r"\[IMAGE\]", flags=re.IGNORECASE)
CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
WHITESPACE_RE = re.compile(r"[\s\u0085\u2028\u2029]+")
LETTER_PREFIX_RE = re.compile(r"^[A-Z]\d?\s*[\.\-:]\s+")
GLUED_PUNCT_RE = re.compile(r"([.!?])([A-Z][a-z])")
GLUED_PAREN_RE = re.compile(r"([)\]])([A-Za-z]{2,})")
GLUED_MODULO_RE = re.compile(r"\b(modulo|mod)(\d+)", flags=re.IGNORECASE)
GLUED_HEADER_RE = re.compile(
    r"([a-z]{3,})(The|This|There|These|Each|Every|You|Your|Given|Print|Output|Input|"
    r"Find|For|If|In|On|We|Let|It|Here|Write|Return|Determine|Calculate|Count|Consider|"
    r"Suppose|Constraints|Note|Example|Sample)\b"
)
REDUNDANT_TAIL_RE = re.compile(
    r"\s*(?:-----\s*(?:Examples?|Sample\s+Input|Note|Explanation)\s*-----"
    r"|(?:\bExample\s*1\s*:|\bSample\s+Input\s*1?\s*:|\bExamples\s+Input\b|\bHacks\s+To\s+hack\b)).*$",
    flags=re.IGNORECASE,
)

UNICODE_REPLACEMENTS = str.maketrans({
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
})

LATEX_CLEAN_RULES = [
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
    (re.compile(r"\\(?:min|max|log|gcd|lcm|sin|cos|tan|sqrt)(?![a-zA-Z])"), lambda m: m.group(0)[1:]),
    (re.compile(r"\\([%_{}&$#])"), r"\1"),
    (re.compile(r"\\(?:left|right|displaystyle|limits|quad|qquad|,|;|!)(?![a-zA-Z])"), " "),
    (re.compile(r"\\[a-zA-Z]+"), " "),
    (re.compile(r"\\\\"), " "),
    (re.compile(r"\\"), " "),
    (re.compile(r"\s*-----[^-]{1,25}-----\s*"), " "),
    (re.compile(r"\s*------\s*"), " "),
]


def clean_single_line(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return WHITESPACE_RE.sub(" ", html.unescape(str(value))).strip()


def fix_glued_spacing(text: str) -> str:
    s = GLUED_MODULO_RE.sub(r"\1 \2", text)
    s = GLUED_PUNCT_RE.sub(r"\1 \2", s)
    s = GLUED_PAREN_RE.sub(r"\1 \2", s)
    s = GLUED_HEADER_RE.sub(r"\1 \2", s)
    return WHITESPACE_RE.sub(" ", s).strip()


def e1_clean_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = CTRL_ZW_RE.sub("", s)
    s = s.translate(UNICODE_REPLACEMENTS)
    s = IMAGE_TOKEN_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = MD_LINK_RE.sub(r"\1", s)
    s = MD_FENCE_RE.sub(" ", s)
    s = MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
    s = MD_CODE_RE.sub(r"\1", s)
    s = MD_HEADING_RE.sub(" ", s)
    s = s.replace("**", "").replace("`", "")
    for pat, repl in LATEX_CLEAN_RULES:
        s = pat.sub(repl, s)
    s = s.replace("$$", " ").replace("$", " ")
    s = fix_glued_spacing(s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def e1_dedup_key(cleaned_text: str) -> str:
    return WHITESPACE_RE.sub(" ", cleaned_text.lower()).strip()


def trim_clean_phrase(text: str, max_chars: int) -> str:
    s = clean_single_line(text).strip(" .,:;-\"'`")
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(cut) < max_chars // 2:
        cut = s[:max_chars].rstrip(" ,;:-")
    return cut


def strip_contest_letter_prefix(title: str) -> str:
    s = clean_single_line(title)
    m = re.match(r"^AtCoder\s+[^-]{3,50}\s+-\s+(.+)$", s)
    if m:
        s = m.group(1).strip()
    stripped = LETTER_PREFIX_RE.sub("", s).strip()
    return stripped if len(stripped) >= 2 else s


def shorten_description(text: str, max_chars: int) -> str:
    s = clean_single_line(text)
    s = fix_glued_spacing(s)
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


def format_desc(raw_desc: object, max_chars: int = 2000) -> str:
    s = e1_clean_text(raw_desc)
    s = re.sub(r"^(?:problem\s+statement|problem\s+description)\.?\s*", "", s, flags=re.IGNORECASE).strip()
    return shorten_description(s, max_chars)


def format_title(raw_title: object, max_chars: int = 75) -> str:
    t = e1_clean_text(raw_title)
    t = strip_contest_letter_prefix(t)
    t = re.sub(r"^\d+_[A-Z]\d?\.\s*", "", t).strip()
    return trim_clean_phrase(t, max_chars)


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


def format_examples_to_sample_io(raw_examples: object, max_samples: int = 2, max_io_chars: int = 200) -> str:
    if raw_examples is None or (isinstance(raw_examples, float) and pd.isna(raw_examples)):
        return "[]"
    pairs: list[dict[str, str]] = []
    obj = raw_examples
    if isinstance(obj, str):
        s = obj.strip()
        if not s or s == "[]":
            return "[]"
        try:
            obj = json.loads(s)
        except Exception:
            try:
                obj = ast.literal_eval(s)
            except Exception:
                return "[]"
    if isinstance(obj, list):
        for item in obj[:max_samples]:
            if isinstance(item, dict) and ("input" in item or "output" in item):
                pairs.append({
                    "input": stringify_io_item(item.get("input", ""), max_io_chars),
                    "output": stringify_io_item(item.get("output", ""), max_io_chars),
                })
    return json.dumps(pairs, ensure_ascii=False) if pairs else "[]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a verified, unseen 45-problem demo CSV from LiveCodeBench test6.jsonl."
    )
    parser.add_argument(
        "--raw-jsonl",
        type=Path,
        default=None,
        help="Optional local path to test6.jsonl. If omitted, streams directly from Hugging Face without storing the 134 MB raw file on disk.",
    )
    parser.add_argument(
        "--existing-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "taco_preprocessed.csv",
        help="Existing project dataset CSV used to verify zero overlap (train+val+test).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_45.csv",
        help="Output 5-column demo CSV matching the project schema.",
    )
    parser.add_argument(
        "--out-provenance",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_45_provenance.csv",
        help="Output companion CSV recording exact upstream LiveCodeBench provenance per row.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=15,
        help="Number of problems to sample per class (default: 15 -> 45 total).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for unbiased stratified sampling (default: 42).",
    )
    return parser.parse_args()


def iter_source_records(raw_path: Path | None):
    """Yield (line_no, record_dict) while computing exact byte count and SHA-256."""
    h = hashlib.sha256()
    total_bytes = 0
    if raw_path is not None and raw_path.exists():
        with raw_path.open("rb") as f:
            for line_no, raw_line in enumerate(f, start=1):
                total_bytes += len(raw_line)
                h.update(raw_line)
                yield line_no, json.loads(raw_line.decode("utf-8")), total_bytes, h
    else:
        print(f"Streaming directly from {SOURCE_RAW_URL} ...", flush=True)
        req = urllib.request.Request(SOURCE_RAW_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            for line_no, raw_line in enumerate(resp, start=1):
                total_bytes += len(raw_line)
                h.update(raw_line)
                yield line_no, json.loads(raw_line.decode("utf-8")), total_bytes, h


def load_existing_keys(existing_csv: Path) -> tuple[set[str], set[str]]:
    df = pd.read_csv(existing_csv, usecols=["title", "description"], low_memory=False)
    desc_keys = {e1_dedup_key(str(d)) for d in df["description"].dropna()}
    title_keys = {e1_dedup_key(str(t)) for t in df["title"].dropna()}
    return desc_keys, title_keys


def main() -> None:
    args = parse_args()

    existing_desc_keys, existing_title_keys = load_existing_keys(args.existing_csv)
    print(
        f"Loaded overlap reference from {args.existing_csv}: "
        f"{len(existing_desc_keys):,} descriptions, {len(existing_title_keys):,} titles"
    )

    candidates: list[dict[str, object]] = []
    seen_local_desc: set[str] = set()
    skipped_overlap_desc = 0
    skipped_overlap_title = 0
    skipped_short_or_invalid = 0
    total_bytes = 0
    final_hasher = None

    for line_no, rec, total_bytes, final_hasher in iter_source_records(args.raw_jsonl):
        raw_diff = str(rec.get("difficulty", "")).strip().lower()
        if raw_diff not in CLASS_TO_SCORE_3CLASS:
            skipped_short_or_invalid += 1
            continue

        raw_title = str(rec.get("question_title", "")).strip()
        raw_content = str(rec.get("question_content", "")).strip()
        cleaned_desc = format_desc(raw_content, max_chars=2000)
        cleaned_title = format_title(raw_title, max_chars=75)
        sample_io = format_examples_to_sample_io(
            rec.get("public_test_cases"), max_samples=2, max_io_chars=200
        )

        if len(cleaned_title) < 2 or len(cleaned_desc) < 80 or sample_io == "[]":
            skipped_short_or_invalid += 1
            continue

        desc_key = e1_dedup_key(cleaned_desc)
        title_key = e1_dedup_key(cleaned_title)

        if desc_key in existing_desc_keys or desc_key in seen_local_desc:
            skipped_overlap_desc += 1
            continue
        if title_key in existing_title_keys:
            skipped_overlap_title += 1
            continue

        seen_local_desc.add(desc_key)
        candidates.append(
            {
                # Exact 5 project schema columns
                "title": cleaned_title,
                "description": cleaned_desc,
                "sample_io": sample_io,
                "problem_class": raw_diff,
                "problem_score": int(CLASS_TO_SCORE_3CLASS[raw_diff]),
                # Upstream provenance metadata (for verification CSV only)
                "source_repo": REPO_ID,
                "source_file": SOURCE_FILE,
                "source_line_number": int(line_no),
                "question_id": str(rec.get("question_id", "")),
                "platform": str(rec.get("platform", "")),
                "contest_id": str(rec.get("contest_id", "")),
                "contest_date": str(rec.get("contest_date", "")),
                "raw_question_title": raw_title,
                "raw_difficulty": raw_diff,
                "source_url": SOURCE_BLOB_URL,
            }
        )

    sha256_hex = final_hasher.hexdigest() if final_hasher else ""
    print(f"Verified upstream source: {SOURCE_RAW_URL} ({total_bytes:,} bytes, sha256={sha256_hex})")

    cand_df = pd.DataFrame(candidates)
    print(
        f"Valid unseen candidates: {len(cand_df)} "
        f"(skipped_overlap_desc={skipped_overlap_desc}, "
        f"skipped_overlap_title={skipped_overlap_title}, "
        f"skipped_short_or_invalid={skipped_short_or_invalid})"
    )
    print("Candidate counts by class:", cand_df["problem_class"].value_counts().to_dict())

    # Deterministic, unbiased stratified sample of `per_class` per class
    sampled_parts = []
    for cls in ["easy", "medium", "hard"]:
        cls_df = cand_df[cand_df["problem_class"] == cls].sort_values(
            by=["contest_date", "question_id"], ascending=[False, True]
        )
        if len(cls_df) < args.per_class:
            raise RuntimeError(
                f"Not enough unseen candidates for class '{cls}': found {len(cls_df)}, need {args.per_class}"
            )
        sampled_parts.append(cls_df.sample(n=args.per_class, random_state=args.seed))

    selected_df = pd.concat(sampled_parts, ignore_index=True)
    selected_df = selected_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    demo_df = selected_df[EXPECTED_COLUMNS].copy()
    demo_df["problem_score"] = demo_df["problem_score"].astype("int64")

    prov_cols = [
        "demo_row_index",
        "source_repo",
        "source_file",
        "source_line_number",
        "question_id",
        "platform",
        "contest_id",
        "contest_date",
        "raw_question_title",
        "title",
        "raw_difficulty",
        "problem_class",
        "problem_score",
        "source_url",
    ]
    prov_df = selected_df.copy()
    prov_df.insert(0, "demo_row_index", range(len(prov_df)))
    prov_df = prov_df[prov_cols]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_provenance.parent.mkdir(parents=True, exist_ok=True)
    demo_df.to_csv(args.out_csv, index=False, encoding="utf-8")
    prov_df.to_csv(args.out_provenance, index=False, encoding="utf-8")

    print(f"\nSaved demo CSV      : {args.out_csv} ({len(demo_df)} rows)")
    print(f"Saved provenance CSV: {args.out_provenance} ({len(prov_df)} rows)")
    print("Demo class counts   :", demo_df["problem_class"].value_counts().to_dict())
    print("Demo platform counts:", prov_df["platform"].value_counts().to_dict())
    print(
        "Demo date range     :",
        prov_df["contest_date"].min(),
        "to",
        prov_df["contest_date"].max(),
    )


if __name__ == "__main__":
    main()
