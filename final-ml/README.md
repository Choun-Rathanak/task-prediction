# 6-Step ML Pipeline Package (`final-ml/`)

A self-contained, plain-English walkthrough and modular Python package mapping our **6-step ML pipeline diagram** to the actual repository (**3-class algorithmic difficulty prediction: `Easy = 0`, `Medium = 1`, `Hard = 2`** on competitive programming problems from `BAAI/TACO`).

---

## Quick Index

| Path | What It Contains |
| --- | --- |
| [reports/6_step_pipeline_report.md](reports/6_step_pipeline_report.md) | Plain-English class report covering Steps 01–06 with embedded figures, mini glossary, and 60-second presentation cheat sheet |
| [notebooks/6_step_pipeline_walkthrough.ipynb](notebooks/6_step_pipeline_walkthrough.ipynb) | Runnable, pre-executed Jupyter notebook calling `components/` and generating all 9 charts + `outputs/pipeline_summary.json` |
| [outputs/pipeline_summary.json](outputs/pipeline_summary.json) | Machine-readable verified dataset stats, leakage checks, and CV metrics exported by the notebook |
| [assets/](assets/) | 9 high-resolution (180 DPI), slide-ready PNG charts (`fig_00` through `fig_06c`) |
| [components/config.py](components/config.py) | Verified repo paths, constants, colorblind-friendly palette, random seed, and TensorFlow `GPU`/`CPU` device helper |
| [components/step01_data_collection.py](components/step01_data_collection.py) | Load the 23,189-row 3-class training set + safe schema & missing-value audits (never fits on `taco_test.csv`) |
| [components/step02_data_preprocessing.py](components/step02_data_preprocessing.py) | Stateless shortcut/Markdown/LaTeX cleanup (`clean_text_for_tfidf`), empty `sample_io` handling, and validation |
| [components/step03_feature_engineering.py](components/step03_feature_engineering.py) | 40 domain/constraint features, train-only Word+Char TF-IDF builder, numeric scaler, and cached train embedding loader |
| [components/step04_dataset_splitting.py](components/step04_dataset_splitting.py) | Locked 5-fold Stratified CV (`artifacts/v2_cv_folds.npy`), train/val helper, and zero-leakage assertions |
| [components/step05_model_selection.py](components/step05_model_selection.py) | Reusable model factory (`lr_multiclass`, `lr_ordinal`, `svm_ordinal`, `lgb_ordinal`, `mlp_ordinal`), 2-threshold ordinal wrapper, metrics, and CV tracker loader |
| [components/step06_model_training.py](components/step06_model_training.py) | Leak-free 5-fold CV training runner (`FAST_DEMO` mode), inner-fold cutoff tuning, champion OOF diagnostics, and JSON summary export |

---

## How to Run

Run all commands using the repository's virtual environment (located at `../../.venv/bin/python` relative to `final-ml/`, or activate `source ../.venv/bin/activate` from `task-prediction/`).

### 1. Run Any Pipeline Component Standalone

From `task-prediction/final-ml/`:

```bash
PY="../../.venv/bin/python"

$PY -m components.config
$PY -m components.step01_data_collection
$PY -m components.step02_data_preprocessing
$PY -m components.step03_feature_engineering
$PY -m components.step04_dataset_splitting
$PY -m components.step05_model_selection
$PY -m components.step06_model_training
```

### 2. Open or Re-Run the Walkthrough Notebook

Open [notebooks/6_step_pipeline_walkthrough.ipynb](notebooks/6_step_pipeline_walkthrough.ipynb) in VS Code / JupyterLab using the `.venv` Python kernel and click **Run All**.

- `FAST_DEMO = True` (default) executes a real, leak-free 5-fold CV run across all `23,189` training problems in ~10 seconds on a Mac while comparing our two final models head-to-head: **Logistic Regression Ensemble (LR + LightGBM)** vs. **Linear SVM Ensemble (Linear SVM + MLP)** from `results/v2_experiment_tracker.csv`.
- Re-running the notebook automatically refreshes every chart in `assets/fig_00..06*.png` and `outputs/pipeline_summary.json`.

### 3. Minimal Import Example

```python
from components.step01_data_collection import load_training_dataset
from components.step02_data_preprocessing import preprocess_training_frame
from components.step03_feature_engineering import load_or_extract_domain_features, load_cached_embeddings
from components.step04_dataset_splitting import load_locked_cv_splits
from components.step06_model_training import run_leakfree_cv_experiment

train_df, _ = load_training_dataset(load_bge=False, extract_numeric=False)
prep_df = preprocess_training_frame(train_df)
dom_df, _, _ = load_or_extract_domain_features(include_interactions=True)
embs, _ = load_cached_embeddings(("bge", "qwen3", "gte15b"))
folds, _, _ = load_locked_cv_splits(prep_df)

result = run_leakfree_cv_experiment(
    prep_df, dom_df, folds, model_name="lr_ordinal", embeddings=embs, fast_demo=True
)
print(result["val_macro_f1"], result["qwk"], result["severe_err_pct"])
```

---

## Data Hygiene & Diagram Honesty

- **Classification, not duration regression:** Although the generic slide diagram mentions *task completion records* and *regression algorithms*, this repo predicts **3 ordered difficulty tiers** (`Easy`, `Medium`, `Hard`). Both the report and notebook include an explicit **Diagram-to-Project Mapping Table** at the top.
- **Strict test-set lock:** `data/processed/taco_test.csv` (`2,494` rows, `0` overlapping descriptions with train) is never used for preprocessing fits, feature scaling, model selection, hyperparameter tuning, or cutoff tuning. Any held-out test figure shown is explicitly labeled as a **historical read-only benchmark**.
