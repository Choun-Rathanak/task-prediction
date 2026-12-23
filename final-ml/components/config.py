"""Verified paths, constants, palette, and hardware helpers for the 6-step pipeline.

All paths resolve dynamically relative to ``final-ml/`` inside the repository root,
so every module works whether imported from a notebook or executed via
``python -m components.<module>``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Verified Directory & File Paths
# ---------------------------------------------------------------------------
COMPONENTS_DIR: Path = Path(__file__).resolve().parent
FINAL_ML_DIR: Path = COMPONENTS_DIR.parent
REPO_ROOT: Path = FINAL_ML_DIR.parent

DATA_PROCESSED_DIR: Path = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
RESULTS_DIR: Path = REPO_ROOT / "results"
V2_OOF_DIR: Path = RESULTS_DIR / "v2_oof"

ASSETS_DIR: Path = FINAL_ML_DIR / "assets"
OUTPUTS_DIR: Path = FINAL_ML_DIR / "outputs"
REPORTS_DIR: Path = FINAL_ML_DIR / "reports"
NOTEBOOKS_DIR: Path = FINAL_ML_DIR / "notebooks"

# Key read-only repository artifacts
TACO_COMBINED_CSV: Path = DATA_PROCESSED_DIR / "taco_clean_combined.csv"
TACO_PREPROCESSED_CSV: Path = DATA_PROCESSED_DIR / "taco_preprocessed.csv"
TACO_TRAIN_CSV: Path = DATA_PROCESSED_DIR / "taco_train.csv"
TACO_VAL_CSV: Path = DATA_PROCESSED_DIR / "taco_val.csv"
TACO_TEST_CSV: Path = DATA_PROCESSED_DIR / "taco_test.csv"

V2_FOLDS_NPY: Path = ARTIFACTS_DIR / "v2_cv_folds.npy"
V2_TRACKER_CSV: Path = RESULTS_DIR / "v2_experiment_tracker.csv"
V1_FINAL_TEST_JSON: Path = RESULTS_DIR / "step6_final_test_results.json"
V2_STAGE3_TEST_JSON: Path = RESULTS_DIR / "v2_opt2_final_test_results.json"
V2_MARKDOWN_AUDIT_JSON: Path = ARTIFACTS_DIR / "v2_modernbert" / "section0_markdown_audit.json"

CACHED_TRAIN_EMBEDDINGS: dict[str, Path] = {
    "bge": ARTIFACTS_DIR / "train_bge_head_tail.npy",
    "qwen3": ARTIFACTS_DIR / "train_qwen3_emb_06b.npy",
    "gte15b": ARTIFACTS_DIR / "train_gte_qwen2_15b.npy",
}
CACHED_TRAIN_EMBEDDING_META: dict[str, Path] = {
    "bge": ARTIFACTS_DIR / "train_bge_head_tail_meta.json",
    "qwen3": ARTIFACTS_DIR / "train_qwen3_emb_06b_meta.json",
    "gte15b": ARTIFACTS_DIR / "train_gte_qwen2_15b_meta.json",
}

# ---------------------------------------------------------------------------
# Core Dataset & Task Constants
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
N_SPLITS: int = 5
EXPECTED_TRAIN_ROWS: int = 23189
EXPECTED_TEST_ROWS: int = 2494

CLASS_LABELS: list[int] = [0, 1, 2]
CLASS_NAMES: list[str] = ["Easy", "Medium", "Hard"]
ID_TO_CLASS_NAME: dict[int, str] = {0: "Easy", 1: "Medium", 2: "Hard"}
RAW_TO_3CLASS: dict[str, int] = {
    "easy": 0,
    "medium": 1,
    "medium_hard": 1,
    "hard": 2,
    "very_hard": 2,
}

# ---------------------------------------------------------------------------
# Colorblind-Friendly Palette Shared Across All 7 Figures
# ---------------------------------------------------------------------------
PALETTE: dict[str, str] = {
    "easy": "#1B9E77",        # Teal green
    "medium": "#E69F00",      # Warm amber/orange
    "hard": "#D55E00",        # Vermilion/coral red
    "test_locked": "#7A828E", # Muted slate gray
    "primary": "#2B5B84",     # Deep steel blue
    "secondary": "#4E79A7",   # Medium blue
    "accent": "#6A51A3",      # Muted purple
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "text": "#1E293B",
    "muted_text": "#475569",
}

# ---------------------------------------------------------------------------
# Honest Diagram-to-Project Mapping Table
# ---------------------------------------------------------------------------
DIAGRAM_MAPPING: list[dict[str, str]] = [
    {
        "step": "STEP 01",
        "diagram_label": "Data Collection",
        "diagram_desc": "Gather historical task completion records.",
        "repo_reality": (
            "Load competitive programming problems from BAAI/TACO + augmented sources "
            "(29,029 combined -> 23,189 merged 3-class training rows; 2,494 locked test rows) "
            "labeled Easy=0, Medium=1, Hard=2."
        ),
    },
    {
        "step": "STEP 02",
        "diagram_label": "Data Preprocessing",
        "diagram_desc": "Clean data and handle missing values.",
        "repo_reality": (
            "Drop short/conflicting/duplicate problems, handle empty sample_io ('[]'), "
            "and strip platform/Markdown/LaTeX formatting shortcuts while preserving math constraints."
        ),
    },
    {
        "step": "STEP 03",
        "diagram_label": "Feature Engineering",
        "diagram_desc": "Extract relevant task features.",
        "repo_reality": (
            "Combine 40 numeric domain/constraint/interaction features, pruned Word+Char TF-IDF "
            "(fit strictly on train folds), and 3 cached dense encoders (BGE 768-d, Qwen3 1024-d, gte-Qwen2-1.5B 1536-d)."
        ),
    },
    {
        "step": "STEP 04",
        "diagram_label": "Dataset Splitting",
        "diagram_desc": "Divide data into training, validation, and testing sets.",
        "repo_reality": (
            "Use locked 5-fold Stratified CV (artifacts/v2_cv_folds.npy) across 23,189 training rows "
            "with zero train/val overlap; keep taco_test.csv (2,494 rows, 0 description overlap) strictly locked."
        ),
    },
    {
        "step": "STEP 05",
        "diagram_label": "Model Selection",
        "diagram_desc": "Choose suitable regression algorithms.",
        "repo_reality": (
            "Compare our two best 2-threshold ordinal ensembles head-to-head on locked 5-fold CV: "
            "Logistic Regression Ensemble (LR + LightGBM) vs. Linear SVM Ensemble (Linear SVM + MLP). "
            "Relates to regression via Logistic Regression and cumulative ordinal thresholds p1=P(y>=1), p2=P(y>=2)."
        ),
    },
    {
        "step": "STEP 06",
        "diagram_label": "Model Training",
        "diagram_desc": "Train algorithms to learn task duration patterns.",
        "repo_reality": (
            "Train models inside leak-free 5-fold CV to learn algorithmic difficulty patterns, "
            "tune ordinal cutoffs strictly inside inner folds, and evaluate Macro F1, Medium F1, QWK, "
            "Severe +/-2 Error Rate, and Train-Val gap."
        ),
    },
]


def ensure_repo_on_path() -> Path:
    """Ensure the parent repository root is on ``sys.path`` so ``src.*`` imports work."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return REPO_ROOT


def get_tf_device(prefer_gpu: bool = True) -> str:
    """Return ``'GPU'`` when TensorFlow detects a physical GPU, otherwise ``'CPU'``."""
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        if prefer_gpu and tf.config.list_physical_devices("GPU"):
            return "GPU"
    except Exception:
        pass
    return "CPU"


def verify_environment() -> dict[str, Any]:
    """Return a quick snapshot of verified paths and compute device."""
    return {
        "repo_root": str(REPO_ROOT),
        "final_ml_dir": str(FINAL_ML_DIR),
        "taco_combined_exists": TACO_COMBINED_CSV.exists(),
        "taco_train_exists": TACO_TRAIN_CSV.exists(),
        "taco_test_exists": TACO_TEST_CSV.exists(),
        "v2_folds_exists": V2_FOLDS_NPY.exists(),
        "v2_tracker_exists": V2_TRACKER_CSV.exists(),
        "cached_embeddings_present": {k: p.exists() for k, p in CACHED_TRAIN_EMBEDDINGS.items()},
        "tf_device": get_tf_device(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(verify_environment(), indent=2))
