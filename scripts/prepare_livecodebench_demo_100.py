"""Download, map, deduplicate, and verify a 100-problem demo & testing CSV
directly from Hugging Face `livecodebench/code_generation_lite`
(`test6.jsonl` + `test5.jsonl`).

Every row in the output CSV comes strictly from the official LiveCodeBench
upstream JSONL files (zero synthetic or mock records). Text cleaning and JSON
`sample_io` formatting reuse the exact E1 primitives from
`scripts/prepare_livecodebench_demo.py`, ensuring 100% schema and dtype parity
with `data/demo/livecodebench_demo_45.csv` and all project models.

Deduplication is enforced strictly against:
  - Every CSV under `data/processed/` (train, val, test, preprocessed, combined)
  - `data/demo/livecodebench_demo_45.csv` (and its provenance `question_id`s)
using normalized description keys, exact normalized titles, and alphanumeric
slug-normalized titles (catching hyphen-vs-space LeetCode title matches).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_livecodebench_demo import (  # noqa: E402
    CLASS_TO_SCORE_3CLASS,
    EXPECTED_COLUMNS,
    REPO_ID,
    e1_dedup_key,
    format_desc,
    format_examples_to_sample_io,
    format_title,
)

SOURCE_FILES = ("test6.jsonl", "test5.jsonl")
DEFAULT_CLASS_COUNTS = {"easy": 33, "medium": 34, "hard": 33}
SLUG_NORM_RE = re.compile(r"[^a-z0-9]+")
SIBLING_SUFFIX_RE = re.compile(r"\b(?:i|ii|iii|iv|v|vi|easy|medium|hard|version|part)\b$")


def norm_title_slug(text: object) -> str:
    return SLUG_NORM_RE.sub(" ", str(text or "").lower()).strip()


def base_title_slug(text: object) -> str:
    """Strip trailing Part I/II/III/Easy/Hard tokens to catch sibling problems."""
    t = norm_title_slug(text)
    for _ in range(2):
        nxt = SIBLING_SUFFIX_RE.sub("", t).strip()
        if nxt == t:
            break
        t = nxt
    return t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a verified, unseen 100-problem demo & testing CSV from "
            "LiveCodeBench test6.jsonl and test5.jsonl."
        )
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory of project processed CSVs used to enforce zero overlap.",
    )
    parser.add_argument(
        "--exclude-demo-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_45.csv",
        help="Existing demo CSV whose problems are excluded so all 100 rows are brand new.",
    )
    parser.add_argument(
        "--exclude-demo-provenance",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_45_provenance.csv",
        help="Optional provenance CSV for the excluded demo CSV (excludes by question_id too).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional local directory containing pre-streamed `<stem>_lite.jsonl` "
            "(or raw `<file>.jsonl`) files to avoid re-downloading."
        ),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_100.csv",
        help="Output 5-column demo & testing CSV matching the project schema.",
    )
    parser.add_argument(
        "--out-provenance",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_100_provenance.csv",
        help="Output companion CSV recording exact upstream LiveCodeBench provenance per row.",
    )
    parser.add_argument(
        "--easy",
        type=int,
        default=DEFAULT_CLASS_COUNTS["easy"],
        help="Number of easy problems (default: 33).",
    )
    parser.add_argument(
        "--medium",
        type=int,
        default=DEFAULT_CLASS_COUNTS["medium"],
        help="Number of medium problems (default: 34).",
    )
    parser.add_argument(
        "--hard",
        type=int,
        default=DEFAULT_CLASS_COUNTS["hard"],
        help="Number of hard problems (default: 33).",
    )
    parser.add_argument(
        "--max-tfidf-sim",
        type=float,
        default=0.60,
        help="Reject any candidate with TF-IDF cosine similarity >= this threshold against any existing dataset row (default: 0.60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for unbiased stratified sampling (default: 42).",
    )
    return parser.parse_args()


def load_exclusion_keys(
    processed_dir: Path,
    exclude_demo_csv: Path | None,
    exclude_demo_prov: Path | None,
) -> tuple[set[str], set[str], set[str], set[str], set[str], list[str]]:
    desc_keys: set[str] = set()
    title_keys: set[str] = set()
    slug_keys: set[str] = set()
    base_slug_keys: set[str] = set()
    qid_keys: set[str] = set()
    ref_descriptions_map: dict[str, str] = {}

    csv_paths = sorted(processed_dir.rglob("*.csv")) if processed_dir.exists() else []
    if exclude_demo_csv is not None and exclude_demo_csv.exists():
        csv_paths.append(exclude_demo_csv)

    for csv_path in csv_paths:
        cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
        usecols = [c for c in ("title", "description") if c in cols]
        if not usecols:
            continue
        df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
        if "description" in df:
            for d in df["description"].dropna():
                ds = str(d)
                dk = e1_dedup_key(ds)
                desc_keys.add(dk)
                if dk and dk not in ref_descriptions_map:
                    ref_descriptions_map[dk] = ds
        if "title" in df:
            for t in df["title"].dropna():
                ts = str(t)
                title_keys.add(e1_dedup_key(ts))
                slug_keys.add(norm_title_slug(ts))
                bs = base_title_slug(ts)
                if len(bs) >= 8:
                    base_slug_keys.add(bs)

    if exclude_demo_prov is not None and exclude_demo_prov.exists():
        prov_df = pd.read_csv(exclude_demo_prov, usecols=["question_id"], low_memory=False)
        qid_keys.update(prov_df["question_id"].dropna().astype(str))

    return desc_keys, title_keys, slug_keys, base_slug_keys, qid_keys, list(ref_descriptions_map.values())


def iter_source_file(source_file: str, cache_dir: Path | None):
    """Yield (source_file, line_no, record_dict) from cache or directly from Hugging Face."""
    if cache_dir is not None:
        lite_path = cache_dir / f"{Path(source_file).stem}_lite.jsonl"
        raw_path = cache_dir / source_file
        if lite_path.exists():
            meta_path = cache_dir / f"{Path(source_file).stem}_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                print(
                    f"Using verified local cache for {source_file}: "
                    f"{meta.get('bytes', 0):,} bytes, sha256={meta.get('sha256', 'n/a')}"
                )
            with lite_path.open("r", encoding="utf-8") as f:
                for idx, raw_line in enumerate(f, start=1):
                    rec = json.loads(raw_line)
                    line_no = int(rec.get("_line_no", idx))
                    yield source_file, line_no, rec
            return
        if raw_path.exists():
            h = hashlib.sha256()
            total_bytes = 0
            with raw_path.open("rb") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    total_bytes += len(raw_line)
                    h.update(raw_line)
                    yield source_file, line_no, json.loads(raw_line.decode("utf-8"))
            print(f"Verified local raw file {source_file}: {total_bytes:,} bytes, sha256={h.hexdigest()}")
            return

    raw_url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{source_file}"
    print(f"Streaming directly from {raw_url} ...", flush=True)
    req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
    h = hashlib.sha256()
    total_bytes = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line_no, raw_line in enumerate(resp, start=1):
            total_bytes += len(raw_line)
            h.update(raw_line)
            yield source_file, line_no, json.loads(raw_line.decode("utf-8"))
    print(f"Verified upstream source: {raw_url} ({total_bytes:,} bytes, sha256={h.hexdigest()})")


def main() -> None:
    args = parse_args()
    class_targets = {
        "easy": args.easy,
        "medium": args.medium,
        "hard": args.hard,
    }

    excl_desc, excl_title, excl_slug, excl_base_slug, excl_qids, ref_descs = load_exclusion_keys(
        args.processed_dir,
        args.exclude_demo_csv,
        args.exclude_demo_provenance,
    )
    print(
        f"Loaded exclusion reference: {len(excl_desc):,} descriptions, "
        f"{len(excl_title):,} titles, {len(excl_slug):,} title slugs, "
        f"{len(excl_base_slug):,} sibling base slugs, "
        f"{len(excl_qids):,} excluded demo question_ids"
    )

    candidates: list[dict[str, object]] = []
    seen_local_desc: set[str] = set()
    seen_local_slug: set[str] = set()
    seen_local_qid: set[str] = set()
    skipped_overlap_desc = 0
    skipped_overlap_title = 0
    skipped_overlap_sibling = 0
    skipped_overlap_qid = 0
    skipped_short_or_invalid = 0
    skipped_local_dup = 0

    for source_file in SOURCE_FILES:
        source_blob_url = f"https://huggingface.co/datasets/{REPO_ID}/blob/main/{source_file}"
        for src_name, line_no, rec in iter_source_file(source_file, args.cache_dir):
            raw_diff = str(rec.get("difficulty", "")).strip().lower()
            if raw_diff not in CLASS_TO_SCORE_3CLASS:
                skipped_short_or_invalid += 1
                continue

            qid = str(rec.get("question_id", "")).strip()
            if qid and qid in excl_qids:
                skipped_overlap_qid += 1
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
            slug_key = norm_title_slug(cleaned_title)
            raw_slug_key = norm_title_slug(raw_title)
            base_slug_key = base_title_slug(cleaned_title)
            raw_base_slug_key = base_title_slug(raw_title)

            if desc_key in excl_desc:
                skipped_overlap_desc += 1
                continue
            if title_key in excl_title or slug_key in excl_slug or raw_slug_key in excl_slug:
                skipped_overlap_title += 1
                continue
            if (
                (len(base_slug_key) >= 8 and base_slug_key in excl_base_slug)
                or (len(raw_base_slug_key) >= 8 and raw_base_slug_key in excl_base_slug)
            ):
                skipped_overlap_sibling += 1
                continue
            if desc_key in seen_local_desc or slug_key in seen_local_slug or (qid and qid in seen_local_qid):
                skipped_local_dup += 1
                continue

            seen_local_desc.add(desc_key)
            seen_local_slug.add(slug_key)
            if qid:
                seen_local_qid.add(qid)

            candidates.append(
                {
                    # Exact 5 project schema columns
                    "title": cleaned_title,
                    "description": cleaned_desc,
                    "sample_io": sample_io,
                    "problem_class": raw_diff,
                    "problem_score": int(CLASS_TO_SCORE_3CLASS[raw_diff]),
                    # Upstream provenance metadata (for companion verification CSV only)
                    "source_repo": REPO_ID,
                    "source_file": src_name,
                    "source_line_number": int(line_no),
                    "question_id": qid,
                    "platform": str(rec.get("platform", "")),
                    "contest_id": str(rec.get("contest_id", "")),
                    "contest_date": str(rec.get("contest_date", "")),
                    "raw_question_title": raw_title,
                    "raw_difficulty": raw_diff,
                    "source_url": source_blob_url,
                }
            )

    cand_df = pd.DataFrame(candidates)
    skipped_near_dup = 0
    if len(cand_df) > 0 and ref_descs and args.max_tfidf_sim < 1.0:
        vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True)
        X_ref = vec.fit_transform(ref_descs)
        X_cand = vec.transform(cand_df["description"].astype(str).tolist())
        max_sims = linear_kernel(X_cand, X_ref).max(axis=1)
        keep_mask = max_sims < args.max_tfidf_sim
        skipped_near_dup = int((~keep_mask).sum())
        cand_df = cand_df.loc[keep_mask].reset_index(drop=True)

    print(
        f"Valid strictly unseen candidates: {len(cand_df)} "
        f"(skipped_overlap_qid={skipped_overlap_qid}, "
        f"skipped_overlap_desc={skipped_overlap_desc}, "
        f"skipped_overlap_title={skipped_overlap_title}, "
        f"skipped_overlap_sibling={skipped_overlap_sibling}, "
        f"skipped_near_dup={skipped_near_dup}, "
        f"skipped_local_dup={skipped_local_dup}, "
        f"skipped_short_or_invalid={skipped_short_or_invalid})"
    )
    print("Candidate counts by class:", cand_df["problem_class"].value_counts().to_dict())

    sampled_parts = []
    for cls in ("easy", "medium", "hard"):
        target_n = class_targets[cls]
        cls_df = cand_df[cand_df["problem_class"] == cls].sort_values(
            by=["contest_date", "question_id"], ascending=[False, True]
        )
        if len(cls_df) < target_n:
            raise RuntimeError(
                f"Not enough unseen candidates for class '{cls}': found {len(cls_df)}, need {target_n}"
            )
        sampled_parts.append(cls_df.sample(n=target_n, random_state=args.seed))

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
    print("Demo source files   :", prov_df["source_file"].value_counts().to_dict())
    print(
        "Demo date range     :",
        prov_df["contest_date"].min(),
        "to",
        prov_df["contest_date"].max(),
    )


if __name__ == "__main__":
    main()
