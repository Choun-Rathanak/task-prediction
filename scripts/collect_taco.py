"""Download and save the BAAI/TACO dataset locally for offline use."""

from __future__ import annotations

import argparse
import ast
import os
import shutil
from collections import Counter
from pathlib import Path

VALID_DIFFICULTIES = ["EASY", "MEDIUM", "MEDIUM_HARD", "HARD", "VERY_HARD"]
VALID_SKILLS = [
    "Data structures",
    "Sorting",
    "Range queries",
    "Complete search",
    "Amortized analysis",
    "Dynamic programming",
    "Bit manipulation",
    "Greedy algorithms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect the BAAI/TACO dataset from Hugging Face and save it to disk."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/BAAI-TACO"),
        help="Destination directory for datasets.save_to_disk (default: data/BAAI-TACO).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/huggingface"),
        help="Local Hugging Face cache directory (default: .cache/huggingface).",
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["ALL"],
        help=f"Optional difficulty filter: ALL or subset of {VALID_DIFFICULTIES}.",
    )
    parser.add_argument(
        "--skills",
        nargs="+",
        default=["ALL"],
        help=f"Optional skill filter: ALL or subset of {VALID_SKILLS}.",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep the temporary Hugging Face cache after saving to disk.",
    )
    return parser.parse_args()


def parse_skill_types(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    try:
        parsed = ast.literal_eval(raw_value)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x) for x in parsed]
    except (ValueError, SyntaxError):
        pass
    return []


def load_taco_dataset(token: str | None, cache_dir: Path):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    # Download the official Parquet shards from BAAI/TACO/ALL so this works
    # reliably on modern `datasets` (>= 4.0) where loading scripts are removed.
    shard_map = {
        "train": [f"ALL/train-{i:05d}-of-00009.parquet" for i in range(9)],
        "test": ["ALL/test-00000-of-00001.parquet"],
    }

    local_files: dict[str, list[str]] = {"train": [], "test": []}
    for split, files in shard_map.items():
        for filename in files:
            print(f"Downloading {filename} ...", flush=True)
            local_path = hf_hub_download(
                repo_id="BAAI/TACO",
                repo_type="dataset",
                filename=filename,
                token=token,
                cache_dir=str(cache_dir / "hub"),
            )
            local_files[split].append(local_path)

    print("Building Hugging Face DatasetDict from Parquet shards ...", flush=True)
    return load_dataset(
        "parquet",
        data_files=local_files,
        cache_dir=str(cache_dir / "datasets"),
    )


def summarize_dataset(dataset_dict) -> None:
    print("\n=== BAAI/TACO Dataset Summary ===")
    for split_name, ds in dataset_dict.items():
        print(f"\nSplit: {split_name} ({len(ds):,} rows)")
        print(f"Columns ({len(ds.column_names)}): {ds.column_names}")

        diff_counts = Counter(ds["difficulty"])
        print("Difficulty distribution:")
        for key, count in sorted(diff_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"  {key}: {count:,}")

        source_counts = Counter(ds["source"])
        print("Source distribution:")
        for key, count in sorted(source_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"  {key}: {count:,}")

        skill_counts: Counter[str] = Counter()
        for raw_skills in ds["skill_types"]:
            skills = parse_skill_types(raw_skills)
            if not skills:
                skill_counts["(none)"] += 1
            else:
                for skill in skills:
                    skill_counts[skill] += 1
        print("Skill types distribution:")
        for key, count in sorted(skill_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"  {key}: {count:,}")


def main() -> None:
    args = parse_args()

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print(
            "Warning: HF_TOKEN is not set in environment; attempting anonymous/cached access.",
            flush=True,
        )

    dataset = load_taco_dataset(token=token, cache_dir=cache_dir)

    if args.difficulties != ["ALL"]:
        allowed_diff = set(args.difficulties)
        dataset = dataset.filter(lambda entry: entry["difficulty"] in allowed_diff)

    if args.skills != ["ALL"]:
        allowed_skills = set(args.skills)
        dataset = dataset.filter(
            lambda entry: bool(set(parse_skill_types(entry["skill_types"])) & allowed_skills)
        )

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving dataset to {output_dir} ...", flush=True)
    dataset.save_to_disk(str(output_dir))
    print(f"Saved successfully to {output_dir}", flush=True)

    summarize_dataset(dataset)

    if not args.keep_cache and cache_dir.exists():
        print(f"\nCleaning up temporary cache at {cache_dir} ...", flush=True)
        shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
