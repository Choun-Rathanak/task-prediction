from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_COMBINED_CSV = DATA_PROCESSED_DIR / "taco_clean_combined.csv"
SPLIT_CSV_PATHS: dict[str, Path] = {
    "train": DATA_PROCESSED_DIR / "taco_train.csv",
    "val": DATA_PROCESSED_DIR / "taco_val.csv",
    "test": DATA_PROCESSED_DIR / "taco_test.csv",
}
DEMO_CSV = PROJECT_ROOT / "data" / "demo" / "livecodebench_demo_45.csv"
E4_RESULTS_JSON = (
    PROJECT_ROOT
    / "results"
    / "e4_svm_3class_balanced"
    / "e4_3class_balanced_results.json"
)

# Exact 3-class balanced configuration used to train the deployed E3/E4 models
KEEP_CLASSES: tuple[str, ...] = ("easy", "medium", "hard")
CLASS_META: dict[str, dict[str, Any]] = {
    "easy": {"label": "Easy", "score": 0},
    "medium": {"label": "Medium", "score": 1},
    "hard": {"label": "Hard", "score": 2},
}
SPLIT_MAX_PER_CLASS: dict[str, int] = {
    "train": 4000,
    "val": 500,
    "test": 500,
}
BALANCING_SEED = 42
DEFAULT_SAMPLE_LIMIT = 60
MAX_SAMPLE_LIMIT = 200


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    id: str
    split: str
    title: str
    description: str
    difficulty: str
    score: int
    search_blob: str

    def to_sample_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "difficulty": self.difficulty,
            "score": self.score,
            "split": self.split,
        }


class DatasetCatalog:
    """Loads and indexes the real project dataset for /dataset-summary and /dataset-problems."""

    def __init__(self) -> None:
        self.total_before_preprocessing: int = 0
        self.total_after_preprocessing: int = 0
        self.train_count: int = 0
        self.validation_count: int = 0
        self.test_count: int = 0
        self.class_counts: dict[str, int] = {cls: 0 for cls in KEEP_CLASSES}
        self.before_detail: str = "Raw combined (5 classes)"
        self.after_detail: str = "Balanced 3-class (5,000/class)"
        self.dataset_name: str = "TACO Combined (3-Class Balanced)"
        self.records: list[DatasetRecord] = []
        self.default_samples: list[dict[str, Any]] = []
        self._load()

    def _count_csv_data_rows(self, path: Path) -> int:
        if not path.exists():
            return 0
        count = 0
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if row:
                    count += 1
        return count

    def _load_balanced_split(self, split_name: str, path: Path) -> list[DatasetRecord]:
        raw_rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                raw_rows.append(row)

        if not raw_rows:
            return []

        y_str = np.array(
            [(r.get("problem_class") or "").strip().lower() for r in raw_rows]
        )
        rng = np.random.default_rng(BALANCING_SEED)
        cap = SPLIT_MAX_PER_CLASS[split_name]

        selected_parts: list[np.ndarray] = []
        for cls in KEEP_CLASSES:
            idx = np.flatnonzero(y_str == cls)
            if len(idx) > cap:
                chosen = np.sort(rng.choice(idx, size=cap, replace=False))
            else:
                chosen = idx
            selected_parts.append(chosen)

        kept_indices = np.sort(np.concatenate(selected_parts)) if selected_parts else np.array([], dtype=int)
        records: list[DatasetRecord] = []
        for raw_idx in kept_indices:
            idx_int = int(raw_idx)
            row = raw_rows[idx_int]
            cls = str(y_str[idx_int])
            title = (row.get("title") or "").strip()
            description = (row.get("description") or "").strip()
            score = int(CLASS_META[cls]["score"])
            records.append(
                DatasetRecord(
                    id=f"{split_name}-{idx_int}",
                    split=split_name,
                    title=title,
                    description=description,
                    difficulty=cls,
                    score=score,
                    search_blob=f"{title} {description} {cls}".lower(),
                )
            )
        return records

    def _build_balanced_sample_list(
        self, records: list[DatasetRecord], limit: int
    ) -> list[dict[str, Any]]:
        """Interleave real problems evenly across Easy, Medium, Hard (preferring test split first)."""
        per_class: dict[str, list[DatasetRecord]] = {cls: [] for cls in KEEP_CLASSES}
        # Prefer held-out test/val samples first, then train, so showcased problems are clean & diverse
        split_priority = {"test": 0, "val": 1, "train": 2}
        ordered = sorted(records, key=lambda r: (split_priority.get(r.split, 3), r.id))
        for rec in ordered:
            if rec.title and rec.description:
                per_class[rec.difficulty].append(rec)

        result: list[dict[str, Any]] = []
        idx = 0
        while len(result) < limit:
            added_any = False
            for cls in KEEP_CLASSES:
                bucket = per_class[cls]
                if idx < len(bucket):
                    result.append(bucket[idx].to_sample_dict())
                    added_any = True
                    if len(result) >= limit:
                        break
            if not added_any:
                break
            idx += 1
        return result

    def _load_from_results_fallback(self) -> None:
        if E4_RESULTS_JSON.exists():
            data = json.loads(E4_RESULTS_JSON.read_text(encoding="utf-8"))
            filtering = data.get("dataset_filtering", {})
            self.train_count = int(filtering.get("train", {}).get("retained_rows", 0))
            self.validation_count = int(filtering.get("val", {}).get("retained_rows", 0))
            self.test_count = int(filtering.get("test", {}).get("retained_rows", 0))
            self.total_after_preprocessing = (
                self.train_count + self.validation_count + self.test_count
            )
            orig_sum = sum(
                int(filtering.get(sp, {}).get("original_rows", 0))
                for sp in ("train", "val", "test")
            )
            self.total_before_preprocessing = orig_sum or self.total_after_preprocessing

            for cls in KEEP_CLASSES:
                label = CLASS_META[cls]["label"]
                self.class_counts[cls] = sum(
                    int(filtering.get(sp, {}).get("class_counts", {}).get(label, 0))
                    for sp in ("train", "val", "test")
                )

        if DEMO_CSV.exists():
            demo_records: list[DatasetRecord] = []
            with DEMO_CSV.open("r", encoding="utf-8", newline="") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    cls = (row.get("problem_class") or "").strip().lower()
                    if cls not in CLASS_META:
                        continue
                    title = (row.get("title") or "").strip()
                    description = (row.get("description") or "").strip()
                    demo_records.append(
                        DatasetRecord(
                            id=f"demo-{idx}",
                            split="demo",
                            title=title,
                            description=description,
                            difficulty=cls,
                            score=int(CLASS_META[cls]["score"]),
                            search_blob=f"{title} {description} {cls}".lower(),
                        )
                    )
            self.records = demo_records
            self.default_samples = self._build_balanced_sample_list(
                self.records, DEFAULT_SAMPLE_LIMIT
            )

    def _load(self) -> None:
        all_splits_exist = all(p.exists() for p in SPLIT_CSV_PATHS.values())
        if not all_splits_exist:
            self._load_from_results_fallback()
            return

        split_records: dict[str, list[DatasetRecord]] = {}
        for split_name, csv_path in SPLIT_CSV_PATHS.items():
            split_records[split_name] = self._load_balanced_split(split_name, csv_path)

        self.train_count = len(split_records["train"])
        self.validation_count = len(split_records["val"])
        self.test_count = len(split_records["test"])
        self.total_after_preprocessing = (
            self.train_count + self.validation_count + self.test_count
        )

        raw_count = self._count_csv_data_rows(RAW_COMBINED_CSV)
        self.total_before_preprocessing = (
            raw_count if raw_count > 0 else self.total_after_preprocessing
        )

        self.records = (
            split_records["test"] + split_records["val"] + split_records["train"]
        )
        for cls in KEEP_CLASSES:
            self.class_counts[cls] = sum(
                1 for rec in self.records if rec.difficulty == cls
            )

        per_class_values = set(self.class_counts.values())
        if len(per_class_values) == 1:
            n_per_class = next(iter(per_class_values))
            self.after_detail = f"Balanced 3-class ({n_per_class:,}/class)"
        else:
            self.after_detail = "Cleaned 3-class dataset"

        self.default_samples = self._build_balanced_sample_list(
            self.records, DEFAULT_SAMPLE_LIMIT
        )

    def get_summary(self) -> dict[str, Any]:
        return {
            "totalBeforePreprocessing": self.total_before_preprocessing,
            "totalAfterPreprocessing": self.total_after_preprocessing,
            "trainCount": self.train_count,
            "validationCount": self.validation_count,
            "testCount": self.test_count,
            "beforePreprocessingDetail": self.before_detail,
            "afterPreprocessingDetail": self.after_detail,
            "datasetName": self.dataset_name,
            "classDistribution": [
                {
                    "difficulty": cls,
                    "label": CLASS_META[cls]["label"],
                    "score": CLASS_META[cls]["score"],
                    "count": self.class_counts[cls],
                }
                for cls in KEEP_CLASSES
            ],
            "totalMatchingSamples": len(self.records),
            "sampleProblems": self.default_samples,
        }

    def search_problems(
        self,
        search: str = "",
        difficulty: str = "all",
        limit: int = DEFAULT_SAMPLE_LIMIT,
    ) -> dict[str, Any]:
        clamped_limit = max(1, min(int(limit), MAX_SAMPLE_LIMIT))
        query = search.strip().lower()
        normalized_diff = difficulty.strip().lower()

        if not query and normalized_diff in ("", "all"):
            items = (
                self.default_samples[:clamped_limit]
                if clamped_limit <= len(self.default_samples)
                else self._build_balanced_sample_list(self.records, clamped_limit)
            )
            return {
                "totalMatches": len(self.records),
                "items": items,
            }

        matches: list[DatasetRecord] = []
        for rec in self.records:
            if normalized_diff not in ("", "all") and rec.difficulty != normalized_diff:
                continue
            if query and query not in rec.search_blob:
                continue
            matches.append(rec)

        # When filtering without a specific text query (or with many results), interleave classes if 'all'
        if normalized_diff in ("", "all") and len(matches) > clamped_limit:
            items = self._build_balanced_sample_list(matches, clamped_limit)
        else:
            items = [rec.to_sample_dict() for rec in matches[:clamped_limit]]

        return {
            "totalMatches": len(matches),
            "items": items,
        }
