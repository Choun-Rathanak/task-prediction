"""Insert real, non-duplicate competitive programming problems into taco_clean_combined.csv
so that after E1 cleaning & deduplication, each of `medium`, `medium_hard`, `hard`, and
`very_hard` reaches 5,000 tasks (balancing against `easy`).

All inserted tasks come exclusively from real competitive programming sources calibrated
to TACO's 5-class ordinal difficulty scale:
  1. open-r1/codeforces (official Codeforces rating)
  2. Qwen/CodeElo (official Codeforces rating)
  3. data/problems_data.csv (Kattis problem_score)
  4. caomingpei/atcoder-problems (official AtCoder difficulty rating)
  5. open-r1/ioi (International Olympiad in Informatics -> very_hard)
  6. RUC-AIBOX/ICPC-Eval (ICPC Regional/Finals -> very_hard / hard)
  7. codegenning/usacobench_formatted (USACO Silver/Gold/Platinum)
  8. newfacade/LeetCodeDataset & greengerong/leetcode (LeetCode Medium/Hard)
  9. deepmind/code_contests (CF / AtCoder / CodeChef)
 10. nvidia/OpenCodeReasoning (additional real rated CP problems)
"""

from __future__ import annotations

import argparse
import ast
import csv
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format_taco_single_line_csv as fmt

COLUMNS = ["title", "description", "sample_io", "problem_class", "problem_score"]
CLASS_TO_SCORE = {
    "easy": 0,
    "medium": 1,
    "medium_hard": 2,
    "hard": 3,
    "very_hard": 4,
}
TARGET_CLASSES = ["medium", "medium_hard", "hard", "very_hard"]

# Same cleaning primitives used in E1 so deduplication keys match E1 1-to-1
HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]{1,80})\]\([^)]*\)?")
MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#-]*")
MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
MD_CODE_RE = re.compile(r"`([^`]+)`")
MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
IMAGE_TOKEN_RE = re.compile(r"\[IMAGE\]", flags=re.IGNORECASE)
CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")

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
    s = fmt.fix_glued_spacing(s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def e1_dedup_key(cleaned_desc: str) -> str:
    return WHITESPACE_RE.sub(" ", cleaned_desc.lower()).strip()


def format_desc(raw_desc: object, max_chars: int = 2000) -> str:
    s = e1_clean_text(raw_desc)
    # Strip common boilerplate intro lines like "Problem Statement" or "Problem description."
    s = re.sub(r"^(?:problem\s+statement|problem\s+description)\.?\s*", "", s, flags=re.IGNORECASE).strip()
    return fmt.shorten_description(s, max_chars)


def format_title(raw_title: object, desc: str, max_chars: int = 75) -> str:
    t = e1_clean_text(raw_title)
    t = fmt.strip_contest_letter_prefix(t)
    t = re.sub(r"^\d+_[A-Z]\d?\.\s*", "", t).strip()
    if not t or len(t) < 2:
        t = fmt.extract_title_from_description(desc, max_chars)
    return fmt.trim_clean_phrase(t, max_chars)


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

    if hasattr(obj, "tolist"):
        obj = obj.tolist()

    if isinstance(obj, list):
        for item in obj[:max_samples]:
            if hasattr(item, "tolist"):
                item = item.tolist()
            if isinstance(item, dict) and ("input" in item or "output" in item):
                pairs.append({
                    "input": fmt.stringify_io_item(item.get("input", ""), max_io_chars),
                    "output": fmt.stringify_io_item(item.get("output", ""), max_io_chars),
                })
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                pairs.append({
                    "input": fmt.stringify_io_item(item[0], max_io_chars),
                    "output": fmt.stringify_io_item(item[1], max_io_chars),
                })

    return json.dumps(pairs, ensure_ascii=False) if pairs else "[]"


def map_cf_rating(r: float) -> str:
    if r < 1300:
        return "easy"
    if r <= 1500:
        return "medium"
    if r <= 1800:
        return "medium_hard"
    if r <= 2300:
        return "hard"
    return "very_hard"


def map_at_rating(r: float) -> str:
    if r < 600:
        return "easy"
    if r < 1100:
        return "medium"
    if r < 1600:
        return "medium_hard"
    if r < 2200:
        return "hard"
    return "very_hard"


def map_kt_score(s: float) -> str:
    if s < 2.8:
        return "easy"
    if s < 4.5:
        return "medium"
    if s < 6.0:
        return "medium_hard"
    if s < 7.8:
        return "hard"
    return "very_hard"


def compute_base_e1_state(base_df: pd.DataFrame) -> tuple[dict[str, int], set[str], set[str], set[str]]:
    """Simulate E1 cleaning & dedup on base_df to know exact E1 post-dedup counts & keys."""
    tmp = base_df.copy()
    tmp["_t"] = tmp["title"].map(e1_clean_text)
    tmp["_d"] = tmp["description"].map(e1_clean_text)
    tmp["_k"] = tmp["_d"].map(e1_dedup_key)
    tmp["_p120"] = tmp["_k"].str.slice(0, 120)
    tmp["_tk"] = tmp["_t"].str.lower().str.strip()

    # Keep all base keys (including ones dropped by E1 so we never re-introduce a conflicting desc!)
    all_desc_keys = set(tmp["_k"])
    all_prefix_keys = set(tmp["_p120"])
    all_title_keys = set(tmp["_tk"])

    # Simulate exact E1 filters
    valid = tmp[(tmp["_d"].str.len() >= 20) & (tmp["_t"].str.len() >= 2)].copy()
    conflict = valid.groupby("_k")["problem_score"].transform("nunique") > 1
    valid = valid[~conflict].drop_duplicates(subset=["_k"], keep="first")
    e1_counts = valid["problem_class"].value_counts().to_dict()
    return e1_counts, all_desc_keys, all_prefix_keys, all_title_keys


def iter_candidate_sources(extra_dir: Path, kattis_csv: Path, title_cache_path: Path):
    """Yield (source_tag, title, raw_desc, raw_sample_io, mapped_class) in quality order."""
    at_models = json.loads((extra_dir / "atcoder_problem_models.json").read_text(encoding="utf-8"))
    at_titles = json.loads(title_cache_path.read_text(encoding="utf-8")).get("atcoder", {})
    rev_at: dict[str, list[str]] = {}
    for pid, t in at_titles.items():
        clean_t = fmt.strip_contest_letter_prefix(t).lower()
        rev_at.setdefault(clean_t, []).append(pid)

    # 1. open-r1/codeforces (rated, plus high-letter unrated Div1/ICPC problems)
    cf = pd.read_parquet(extra_dir / "open_r1_codeforces_slim.parquet")
    cf_rated = cf[cf["rating"].notna() & cf["description"].notna() & cf["title"].notna()]
    for r in cf_rated.itertuples():
        cls = map_cf_rating(float(r.rating))
        if cls in TARGET_CLASSES:
            yield ("open_r1_codeforces", r.title, r.description, r.examples, cls)

    cf_unrated = cf[cf["rating"].isna() & cf["description"].notna() & cf["title"].notna()]
    for r in cf_unrated.itertuples():
        idx_letter = str(r.index or "").strip().upper()[:1]
        cls = "hard" if idx_letter in ("D", "E") else ("very_hard" if idx_letter in ("F", "G", "H", "I", "J", "K", "L") else None)
        if cls:
            yield ("open_r1_cf_unrated", r.title, r.description, r.examples, cls)

    # 2. Qwen/CodeElo
    elo_path = extra_dir / "codeelo_slim.parquet"
    if elo_path.exists():
        elo = pd.read_parquet(elo_path)
        elo = elo[elo["rating"].notna() & elo["description"].notna() & elo["title"].notna()]
        for r in elo.itertuples():
            cls = map_cf_rating(float(r.rating))
            if cls in TARGET_CLASSES:
                yield ("codeelo", r.title, r.description, r.examples, cls)

    # 3. Kattis problems_data.csv
    kt = pd.read_csv(kattis_csv, low_memory=False)
    kt = kt[kt["description"].notna() & kt["title"].notna() & kt["problem_score"].notna()]
    for r in kt.itertuples():
        cls = map_kt_score(float(r.problem_score))
        if cls in TARGET_CLASSES:
            yield ("kattis", r.title, r.description, r.sample_io, cls)

    # 4. AtCoder problems (official AtCoder difficulty rating + unrated ARC/AGC/JOI/JSC)
    at = pd.read_parquet(extra_dir / "atcoder_problems_slim.parquet")
    at["pid"] = at["url"].astype(str).str.rstrip("/").str.split("/").str[-1].str.lower()
    for r in at.itertuples():
        if pd.isna(r.description):
            continue
        t = fmt.strip_contest_letter_prefix(at_titles.get(r.pid, ""))
        if not t:
            continue
        rating = at_models.get(r.pid, {}).get("difficulty")
        cls = None
        if rating is not None:
            cls = map_at_rating(float(rating))
        elif r.pid.startswith(("agc", "arc", "jsc", "joi")):
            letter = r.pid.rsplit("_", 1)[-1]
            if r.pid.startswith("agc") or letter in ("d", "e", "f", "g"):
                cls = "very_hard"
            elif letter == "c":
                cls = "hard"
            elif letter == "b":
                cls = "medium_hard"
        elif re.match(r"^abc\d+_(?:g|h|ex)$", r.pid):
            cls = "very_hard"
        elif re.match(r"^abc\d+_f$", r.pid):
            cls = "hard"
        if cls in TARGET_CLASSES:
            yield ("atcoder", t, r.description, r.cases_json, cls)

    # 5. IOI (International Olympiad in Informatics -> very_hard)
    ioi_path = extra_dir / "ioi_slim.parquet"
    if ioi_path.exists():
        ioi = pd.read_parquet(ioi_path)
        for r in ioi.itertuples():
            if pd.notna(r.statement) and pd.notna(r.name):
                yield ("ioi", f"{r.name} (IOI {r.year})", r.statement, "[]", "very_hard")

    # 6. ICPC-Eval (ICPC Regional / Finals -> very_hard)
    icpc_path = extra_dir / "icpc_eval_slim.parquet"
    if icpc_path.exists():
        icpc = pd.read_parquet(icpc_path)
        for r in icpc.itertuples():
            if pd.notna(r.description) and pd.notna(r.title):
                yield ("icpc_eval", r.title, r.description, r.examples, "very_hard")

    # 7. USACO (Silver -> medium, Gold -> hard, Platinum -> very_hard)
    us = pd.read_parquet(extra_dir / "usaco_slim.parquet")
    us_map = {"silver": "medium", "gold": "hard", "platinum": "very_hard"}
    for r in us.itertuples():
        cls = us_map.get(str(r.difficulty).strip().lower())
        if cls and pd.notna(r.question):
            raw_id = re.sub(r"^\d+_(?:bronze|silver|gold|platinum)_", "", str(r.id), flags=re.IGNORECASE)
            title = fmt.slug_to_title(raw_id)
            yield ("usaco", title, r.question, "[]", cls)

    # 8. newfacade/LeetCodeDataset (Medium -> medium, Hard -> medium_hard)
    lc2_path = extra_dir / "leetcode_dataset_v2.parquet"
    if lc2_path.exists():
        lc2 = pd.read_parquet(lc2_path)
        for r in lc2.itertuples():
            cls = "medium" if r.difficulty == "Medium" else ("medium_hard" if r.difficulty == "Hard" else None)
            if cls and pd.notna(r.problem_description):
                title = fmt.slug_to_title(str(r.task_id))
                yield ("leetcode_v2", title, r.problem_description, getattr(r, "input_output", "[]"), cls)

    # 9. greengerong/leetcode
    lc1 = pd.read_parquet(extra_dir / "leetcode_slim.parquet")
    for r in lc1.itertuples():
        cls = "medium" if r.difficulty == "Medium" else ("medium_hard" if r.difficulty == "Hard" else None)
        if cls and pd.notna(r.content) and pd.notna(r.title):
            yield ("leetcode_v1", r.title, r.content, "[]", cls)

    # 10. DeepMind CodeContests (cf_rating + AtCoder source=5 + CodeChef difficulty enum)
    cc = pd.read_parquet(extra_dir / "code_contests_slim.parquet")
    for r in cc.itertuples():
        if pd.isna(r.description):
            continue
        cls = None
        title = str(r.name or "").strip()
        if pd.notna(r.cf_rating) and float(r.cf_rating) > 0:
            cls = map_cf_rating(float(r.cf_rating))
            title = re.sub(r"^\d+_[A-Z]\d?\.\s*", "", title).strip()
        elif r.source == 5 and " - " in title:
            clean_t = title.split(" - ", 1)[1].strip()
            for pid in rev_at.get(clean_t.lower(), []):
                rt = at_models.get(pid, {}).get("difficulty")
                if rt is not None:
                    cls = map_at_rating(float(rt))
                    title = clean_t
                    break
        elif r.source == 1:
            d = int(r.difficulty) if pd.notna(r.difficulty) else 0
            cls = {2: "medium", 3: "medium_hard", 4: "hard", 5: "very_hard"}.get(d)
        if cls in TARGET_CLASSES:
            yield ("code_contests", title, r.description, r.sample_io_json, cls)

    # 10.5 Project Euler (official difficulty percentage 5%..100%)
    pe_path = extra_dir / "project_euler_full.parquet"
    if pe_path.exists():
        pe = pd.read_parquet(pe_path).drop_duplicates(subset=["id"])
        for r in pe.itertuples():
            if pd.isna(r.problem) or pd.isna(r.title) or pd.isna(r.diff_rate):
                continue
            m_pct = re.search(r"(\d+)", str(r.diff_rate))
            if not m_pct:
                continue
            pct = int(m_pct.group(1))
            if pct >= 60:
                cls = "very_hard"
            elif pct >= 45:
                cls = "hard"
            elif pct >= 25:
                cls = "medium_hard"
            elif pct >= 15:
                cls = "medium"
            else:
                continue
            ans = "" if pd.isna(r.numerical_answer) else str(r.numerical_answer).strip()
            io_str = json.dumps([{"input": "", "output": ans}], ensure_ascii=False) if ans else "[]"
            yield ("project_euler", str(r.title), str(r.problem), io_str, cls)

    # 10.5b Additional recent Project Euler problems (ids > 918 in project_euler.parquet)
    pe_extra_path = extra_dir / "project_euler.parquet"
    if pe_extra_path.exists() and pe_path.exists():
        known_pe_ids = set(pd.read_parquet(pe_path)["id"].astype(int))
        pe_ex = pd.read_parquet(pe_extra_path)
        for r in pe_ex.itertuples():
            if int(r.id) in known_pe_ids or pd.isna(r.problem):
                continue
            ans = "" if pd.isna(r.answer) else str(r.answer).strip()
            io_str = json.dumps([{"input": "", "output": ans}], ensure_ascii=False) if ans else "[]"
            yield ("project_euler_recent", "", str(r.problem), io_str, "very_hard")

    # 10.6 OJBench (NOI / ICPC Olympiad problems)
    oj_path = extra_dir / "ojbench.parquet"
    if oj_path.exists():
        oj = pd.read_parquet(oj_path).drop_duplicates(subset=["id"])
        for r in oj.itertuples():
            if pd.isna(r.prompt):
                continue
            d_str = str(r.difficulty).strip().lower()
            cls = "very_hard" if d_str == "hard" else ("hard" if d_str == "medium" else None)
            if cls:
                prompt_text = str(r.prompt)
                prompt_text = re.sub(r"^###\s*Problem\s+Description\s*", "", prompt_text, flags=re.IGNORECASE).strip()
                yield ("ojbench", "", prompt_text, "[]", cls)

    # 11. nvidia/OpenCodeReasoning (additional real rated CP tasks)
    ocr_path = extra_dir / "ocr_slim.parquet"
    if ocr_path.exists():
        ocr = pd.read_parquet(ocr_path)
        ocr_map = {
            "MEDIUM": "medium",
            "MEDIUM_HARD": "medium_hard",
            "interview": "medium_hard",
            "HARD": "hard",
            "competition": "hard",
            "VERY_HARD": "very_hard",
            "10": "medium_hard",
            "11": "hard",
            "12": "very_hard",
            "13": "very_hard",
            "14": "very_hard",
            "15": "very_hard",
            "16": "very_hard",
            "17": "very_hard",
            "18": "very_hard",
            "19": "very_hard",
            "20": "very_hard",
            "21": "very_hard",
            "22": "very_hard",
            "23": "very_hard",
            "24": "very_hard",
        }
        for r in ocr.itertuples():
            cls = ocr_map.get(str(r.difficulty).strip())
            if cls in TARGET_CLASSES and pd.notna(r.input) and len(str(r.input)) >= 50:
                yield ("opencode_reasoning", "", r.input, "[]", cls)
        # Secondary pass for remaining unallocated competition/Div1-C tasks if still needed
        for r in ocr.itertuples():
            d_val = str(r.difficulty).strip()
            if pd.isna(r.input) or len(str(r.input)) < 50:
                continue
            if d_val == "9":
                yield ("opencode_reasoning", "", r.input, "[]", "medium_hard")
            elif d_val == "competition":
                yield ("opencode_reasoning", "", r.input, "[]", "very_hard")


def main() -> None:
    parser = argparse.ArgumentParser(description="Balance minority classes to target count with real tasks.")
    parser.add_argument("--target", type=int, default=5000, help="Target E1-clean count per minority class.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/taco_clean_combined.csv"),
        help="Target combined CSV path.",
    )
    parser.add_argument(
        "--extra-dir",
        type=Path,
        default=Path("data/raw/extra_sources"),
        help="Directory holding cached extra real problem sources.",
    )
    parser.add_argument(
        "--kattis-csv",
        type=Path,
        default=Path("data/problems_data.csv"),
        help="Path to Kattis problems_data.csv.",
    )
    parser.add_argument(
        "--title-cache",
        type=Path,
        default=Path("data/raw/official_title_cache.json"),
        help="Path to official title cache JSON.",
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        default=Path("data/processed/taco_clean_combined_base.csv"),
        help="Path to the 20,934-row base TACO CSV.",
    )
    args = parser.parse_args()

    # Load base 20,934-row file (create backup from --csv only if --base-csv doesn't exist)
    backup_path = args.base_csv
    if not backup_path.exists():
        backup_path.write_bytes(args.csv.read_bytes())
        print(f"Saved base backup -> {backup_path}")
    base_df = pd.read_csv(backup_path, low_memory=False)
    assert list(base_df.columns) == COLUMNS

    e1_counts, seen_desc, seen_prefix, seen_title = compute_base_e1_state(base_df)
    needed = {c: max(0, args.target - e1_counts.get(c, 0)) for c in TARGET_CLASSES}
    print(f"Base rows ({len(base_df):,}) -> E1 post-dedup counts: {e1_counts}")
    print(f"Exact real rows needed to hit {args.target:,} after E1: {needed}")

    added_rows: list[dict[str, object]] = []
    added_by_class = {c: 0 for c in TARGET_CLASSES}
    added_by_source: dict[str, dict[str, int]] = {}

    for src, raw_title, raw_desc, raw_io, cls in iter_candidate_sources(
        args.extra_dir, args.kattis_csv, args.title_cache
    ):
        if added_by_class[cls] >= needed[cls]:
            if all(added_by_class[c] >= needed[c] for c in TARGET_CLASSES):
                break
            continue

        desc = format_desc(raw_desc, max_chars=2000)
        cleaned_d = e1_clean_text(desc)
        if len(cleaned_d) < 35:
            continue

        title = format_title(raw_title, desc, max_chars=75)
        cleaned_t = e1_clean_text(title)
        if len(cleaned_t) < 3:
            continue

        dk = e1_dedup_key(cleaned_d)
        p120 = dk[:120]
        tk = cleaned_t.lower().strip()
        if dk in seen_desc or p120 in seen_prefix or tk in seen_title:
            continue

        seen_desc.add(dk)
        seen_prefix.add(p120)
        seen_title.add(tk)

        sample_io = format_examples_to_sample_io(raw_io, max_samples=2, max_io_chars=200)
        added_rows.append({
            "title": title,
            "description": desc,
            "sample_io": sample_io,
            "problem_class": cls,
            "problem_score": CLASS_TO_SCORE[cls],
        })
        added_by_class[cls] += 1
        added_by_source.setdefault(src, {c: 0 for c in TARGET_CLASSES})[cls] += 1

    print("\nInserted real rows by source:")
    for src, counts in added_by_source.items():
        print(f"  {src:20s}: {counts} (sum={sum(counts.values()):,})")
    print(f"\nTotal inserted by class: {added_by_class} (total={len(added_rows):,})")
    shortfall = {c: needed[c] - added_by_class[c] for c in TARGET_CLASSES}
    print(f"Remaining shortfall    : {shortfall}")

    combined = pd.concat([base_df, pd.DataFrame(added_rows, columns=COLUMNS)], ignore_index=True)

    tmp_path = args.csv.with_suffix(".csv.tmp")
    combined.to_csv(tmp_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    tmp_path.replace(args.csv)

    with args.csv.open("r", encoding="utf-8", newline=None) as fcheck:
        phys_lines = sum(1 for _ in fcheck)

    size_mb = args.csv.stat().st_size / (1024 * 1024)
    print(f"\nWrote {len(combined):,} rows -> {args.csv} ({size_mb:.2f} MB)")
    print(f"Physical lines: {phys_lines:,} (expected {len(combined) + 1:,})")
    assert phys_lines == len(combined) + 1, "Found embedded newline in augmented CSV!"

    # Verify projected E1 counts
    post_e1_counts, _, _, _ = compute_base_e1_state(combined)
    print(f"Projected exact E1 post-dedup counts: {post_e1_counts}")


if __name__ == "__main__":
    main()
