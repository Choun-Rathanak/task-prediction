# Software Task Difficulty Prediction (3-Class)

This project builds and evaluates machine learning pipelines for **3-class difficulty classification** (`Easy`, `Medium`, `Hard`) of **competitive programming problems** from their title, problem statement, and sample input/output pairs. Despite the repository name, the dataset consists of programming contest problems rather than workplace software tickets or engineering time estimates.

The repository covers the full 3-class modeling lifecycle plus a web application:
- **Data collection, cleaning, and EDA** (`E0–E2`)
- **Balanced 3-class TF-IDF baselines** (`E3` Logistic Regression, `E4` Linear SVM, `E5` Train/Val/Test analysis)
- **v1 Iterative Modeling Pipeline (`Steps 1–6`):** leak-free 5-fold CV, full-data 3-class merging (`23,189` training rows), domain & character-n-gram feature engineering, Head+Tail `BAAI/bge-base-en-v1.5` dense embeddings, Frank & Hall ordinal modeling, regularized LightGBM + Linear Ordinal ensembling, website shortcut auditing, and one-time held-out test evaluation
- **v2 Cycle (in progress):** a locked leak-free 5-fold CV harness (`src/v2_cv_harness.py`), experiment tracker (`results/v2_experiment_tracker.csv`), lightweight CPU-only ordinal benchmarks, Markdown-proxy auditing, and `ModernBERT-base` ordinal fine-tuning
- **Web Application (`backend/` & `src/`):** a FastAPI inference backend (`backend/`) and a React + Vite frontend (`src/`)

The trained v1 final ensemble is serialized to `artifacts/step6_final_ensemble_bundle.joblib` (git-ignored).

---

## Data and 3-Class Label Schema

The primary cleaned input is `data/processed/taco_clean_combined.csv`, built from [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) and augmented with additional competitive programming sources via `scripts/augment_taco_balanced.py` (using source-specific rating thresholds—project labels rather than a universal standard).

| Column | Meaning |
| --- | --- |
| `title` | Problem title |
| `description` | Problem statement |
| `sample_io` | Sample input/output pairs serialized as JSON |
| `problem_class` | Raw source difficulty tag |
| `problem_score` | Raw ordinal difficulty ID |

### 3-Class Target Mapping (`y_3class`)

Raw source labels (`easy`, `medium`, `medium_hard`, `hard`, `very_hard`) are mapped into **3 ordered difficulty classes** (`Easy < Medium < Hard`) so no problems are discarded:

| 3-Class Label | ID | Merged From | Train Rows (`N = 23,189`) | Held-Out Test Rows (`N = 2,494`) |
| --- | ---: | --- | ---: | ---: |
| **Easy** | `0` | `easy` | 7,243 (31.23%) | 500 (20.05%) |
| **Medium** | `1` | `medium`, `medium_hard` | 8,000 (34.50%) | 1,000 (40.10%) |
| **Hard** | `2` | `hard`, `very_hard` | 7,946 (34.27%) | 994 (39.86%) |

- **Full-data merged 3-class split (`v1 Steps 1–6` & `v2`):** `23,189` training rows with **0 overlapping normalized descriptions** against held-out `data/processed/taco_test.csv` (`2,494` rows).
- **Initial balanced 3-class baselines (`E3–E5`):** used a smaller `12,000` train / `1,500` val / `1,500` test subset (`easy`, `medium`, `hard` only, capped at 5,000 per class). Step 1 demonstrated that keeping all rows via the merged 3-class split improved CV Macro F1, halved fold variance, and reduced overfitting.

---

## System Architecture (v1 Final Locked-In Pipeline)

The Step 6 locked-in 3-class model is a **Weighted Frank & Hall Ordinal Cumulative Ensemble** (`0.70` Linear Ordinal + `0.30` LightGBM Ordinal) trained strictly on the `23,189`-row training set:

1. **Feature Extraction (fit strictly inside each fold / training split):**
   - **Word TF-IDF:** Separate `title` `(1,2)` (3k features) and `description` `(1,2, stop_words=None)` (20k features) vectorizers on E1-cleaned text.
   - **Character TF-IDF:** Raw `description` `char_wb (3,5)` (20k features) capturing mathematical symbols and notation.
   - **21 Domain & `sample_io` Numeric Features:** Extracted pre-cleaning — length/line counts (`4`), constraint magnitude `max_power_of_10` (`1`), modulo indicators (`10^9+7`, `998244353`, `mod` count; `3`), math operator counts (`<=`, `>=`, `<`, `>`, `^`, `%`, `sum`, `prod`; `8`), and `sample_io` structure (`num_samples`, avg input/output chars & lines; `5`). Preprocessed via `SimpleImputer(median) → log1p → StandardScaler` for linear models, and median-imputed raw values for trees.
   - **Dense Semantic Embeddings:** Frozen `BAAI/bge-base-en-v1.5` (`768`-d, L2-normalized) using **Head 300 + Tail 200 (`MAX_TOKENS = 500`)** truncation so both problem openings and trailing constraints stay in context.
2. **Branch A (`0.70` weight) — Hybrid Ordinal Logistic Regression:** Two unweighted binary `LogisticRegression(C=0.50, class_weight=None)` classifiers over 43,789 features (43k sparse TF-IDF + 21 scaled numeric + `0.5×` BGE embeddings) predicting $p_{1,\text{LR}} = P(y \ge \text{Medium})$ and $p_{2,\text{LR}} = P(y \ge \text{Hard})$.
3. **Branch B (`0.30` weight) — Regularized LightGBM-Ordinal:** Two unweighted binary `LGBMClassifier` models (`num_leaves=31`, `max_depth=6`, `learning_rate=0.03`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.2`, `reg_alpha=1.0`, `reg_lambda=5.0`) on an **889-d dense matrix** (`768` BGE + `21` raw numeric + `100` `TruncatedSVD(TF-IDF)`), refit with `1,129` (`M1`) and `1,000` (`M2`) trees (`1.15×` CV median early-stopping iteration).
4. **Locked 3-Class Ordinal Decision Rule:**
   $$p_1 = 0.70\,p_{1,\text{LR}} + 0.30\,p_{1,\text{LGBM}}, \qquad p_2 = 0.70\,p_{2,\text{LR}} + 0.30\,p_{2,\text{LGBM}}$$
   Predict **Hard (2)** if $p_2 \ge 0.42$, else **Medium (1)** if $p_1 \ge 0.58$, else **Easy (0)**.

---

## Key Results

### 1. One-Time Held-Out Test Evaluation (`data/processed/taco_test.csv`, `N = 2,494`)

From `reports/step6_final_evaluation_report.md` and `results/step6_final_test_results.json`:

| Model | 5-Fold OOF F1 | **Test Acc** | **Test Macro F1** | Easy F1 | **Med F1** | Hard F1 | **QWK** | Severe ±2 Err | Inf Latency (CPU / MPS) | Bundle Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Baseline `e3` (3-Class LR, 12k) | 0.6441* | 0.6107 | 0.6018 | 0.6152 | 0.4945 | 0.6957 | 0.5567 | 5.49% | 0.06 / 0.06 ms | 0.60 MB |
| Baseline `e4` (3-Class LinearSVC, 12k) | 0.6457* | 0.6195 | 0.6088 | 0.6323 | 0.4890 | 0.7050 | 0.5687 | 5.61% | 0.06 / 0.06 ms | 0.60 MB |
| **Step 2 Sparse+Numeric (LR, CPU-Only)** | 0.6649 | 0.6480 | 0.6461 | 0.6627 | 0.5599 | 0.7156 | 0.6186 | 3.77% | **0.54 / 0.54 ms** | **2.49 MB** |
| Step 3/4 Hybrid Ordinal LR (Fix A2) | 0.6710 | 0.6492 | 0.6481 | 0.6624 | 0.5598 | 0.7221 | 0.6372 | 2.69% | 30.95 / 18.57 ms | 2.17 MB *(+BGE)* |
| Step 5 LightGBM Standalone (Ordinal) | 0.6589 | 0.6447 | 0.6467 | 0.6655 | **0.5743** | 0.7002 | 0.6177 | 3.17% | 30.99 / 18.60 ms | 41.57 MB *(+BGE)* |
| **v1 Final Weighted Ordinal Ensemble** | **0.6757** | **0.6636** | **0.6616** | **0.6734** | **0.5734** | **0.7379** | **0.6577** | **2.33%** | 30.99 / 18.61 ms | 42.24 MB *(+BGE)* |

*\*`e3`/`e4` validation scores reflect their original single-split `N = 1,500` validation set. BGE-based models require the frozen `BAAI/bge-base-en-v1.5` encoder (~418 MB).*

- **Headline gains vs. `e4` LinearSVC (`N = 2,494`):** **+4.41 pp** Test Accuracy (`0.6195 → 0.6636`), **+5.28 pp** Test Macro F1 (`0.6088 → 0.6616`), **+8.44 pp** Medium F1 (`0.4890 → 0.5734`, Medium Recall `38.7% → 52.4%`), **+8.90 pp** QWK (`0.5687 → 0.6577`), and **−58.5%** severe Easy↔Hard (±2) errors (`5.61% → 2.33%`), with a tight `+0.0141` Val–Test Macro F1 gap.
- **Apples-to-apples balanced 3-class subset (`N = 1,500` exact `e3`/`e4` test rows):** Final Ensemble achieves **`0.6676` Test Macro F1** (`+3.15 pp` vs. verified `e4` `0.6361`; `+4.60 pp` vs. `e3` `0.6216`), **`0.6667` Test Accuracy**, **`0.6751` QWK**, and **`3.20%`** severe errors (`−54.3%`).
- **Two clear deployment tiers:**
  - **Best Accuracy:** Final Weighted Ordinal Ensemble (`0.6616` Test Macro F1, `0.6577` QWK, `30.99 ms` CPU / `18.61 ms` MPS per problem).
  - **Ultra-Fast CPU-Only:** Step 2 Sparse+Numeric LR (`0.6461` Test Macro F1 — 97.7% of ensemble F1 — in `0.54 ms/problem` and `2.49 MB` with no neural encoder).

### 2. Shortcut & Formatting Audits

- **Website Shortcut Audit (Step 6, Passed):** Stripping 19 explicit platform/contest terms (`codeforces`, `atcoder`, `leetcode`, `codewars`, `kata`, `coci`, `ioi`, etc.) and boilerplate strings across `5,603` training rows (`24.16%`) reduced full-ensemble 5-Fold CV Macro F1 by only **`−0.0040`** (`0.6756 → 0.6717`), well inside the `0.05` stop gate.
- **Secondary Markdown-Proxy Audit (v2 Section 0, `artifacts/v2_modernbert/section0_markdown_audit.json`):** Stripping Markdown code fences, inline backticks, and `-----Section-----` headers (which skew toward Easy problems in `description_raw`) modified `8,749` rows (`37.73%`) and changed v1 ensemble 5-Fold CV Macro F1 by **`−0.0098`** (`0.6757 → 0.6659`).

### 3. v2 Locked 5-Fold CV Baselines (In Progress)

`src/v2_cv_harness.py` and `notebooks/12_v2_step1_lock_cv_harness.ipynb` lock a deterministic 5-fold split (`artifacts/v2_cv_folds.npy`, zero test/val touches, balanced across every underlying difficulty tier and 3-class label) and log Row-0 3-class baselines in `results/v2_experiment_tracker.csv`:

| `exp_id` | Branch | Train Macro F1 | Val Macro F1 (mean ± std) | Medium F1 | Train–Val Gap | QWK | Severe Err % |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `v2_base_lr_sparse` | `lr` | 0.8486 | 0.6630 ± 0.0076 | 0.5422 | 0.1855 | 0.6557 | 4.46% |
| `v2_base_lr_ordinal` | `lr` | 0.7899 | 0.6703 ± 0.0100 | 0.5560 | **0.1197** | 0.6807 | 2.92% |
| `v2_base_lgb_ordinal` | `lgb` | 0.9876 | 0.6576 ± 0.0085 | 0.5560 | 0.3300 | 0.6543 | 3.32% |
| `v2_base_ensemble_ordinal` | `ensemble` | 0.9004 | **0.6761 ± 0.0107** | **0.5613** | 0.2242 | **0.6926** | **2.51%** |

---

## Project Structure

### Core Code & Scripts

| Path | Purpose |
| --- | --- |
| `src/v2_cv_harness.py` | Shared v2 leak-free 3-class 5-fold CV module (`load_v2_training_data`, `load_v2_folds`, `compute_3class_metrics`, `evaluate_cv_predictions`, `log_v2_experiment`, ordinal utilities). |
| `scripts/collect_taco.py` | Download upstream BAAI/TACO Parquet shards to a local Hugging Face dataset. |
| `scripts/export_taco_csv.py` | Export smaller CSVs from the local TACO dataset. |
| `scripts/format_taco_single_line_csv.py` | Format the five-column combined CSV (`title`, `description`, `sample_io`, `problem_class`, `problem_score`). |
| `scripts/augment_taco_balanced.py` | Augment base TACO with locally supplied extra competitive programming sources. |
| `scripts/convert_problems_jsonl_to_csv.py` | Convert optional `problems_data.jsonl` source files to CSV. |
| `scripts/exp_lightweight_ordinal.py` | CPU-only, low-parameter 3-class 5-fold CV ordinal benchmarks (Ridge, LR, LinearSVC, Residual MLP, Word TF-IDF+Numeric SVM) on cached BGE + numeric features. |
| `backend/` | FastAPI inference server (`main.py`, `dataset_service.py`, `requirements.txt`, `tracked_tasks.json`) serving the trained TF-IDF + Logistic Regression / Linear SVM models. |
| `src/` | React + Vite frontend web application connected to the FastAPI backend (alongside shared `v2_*.py` Python modeling utilities). |

### Notebooks

| Notebook | Stage / Description |
| --- | --- |
| `01_data_collection_and_EDA.ipynb` | **E0:** Inspect class balance, text lengths, duplicates, and text quality. |
| `02_data_cleaning_and_preprocessing.ipynb` | **E1:** Clean HTML/LaTeX/Markdown, drop conflicting/duplicate descriptions, create stratified splits. |
| `03_TFIDF_feature_extraction.ipynb` | **E2:** Fit train-only 10k TF-IDF vectorizer and export `data/features/tfidf/`. |
| `04_TFIDF_logistic_regression.ipynb` | **E3 (3-Class Balanced):** Balanced 3-class Logistic Regression baseline. |
| `05_TFIDF_svm.ipynb` | **E4 (3-Class Balanced):** Balanced 3-class Linear SVM baseline. |
| `06_train_val_test_performance_analysis.ipynb` | **E5:** Combined Train/Val/Test generalization gap analysis for 3-class E3 & E4. |
| `06_step1_cv_and_learning_curves.ipynb` | **v1 Step 1:** Leak-free 5-fold CV, learning curves, and dropped vs. merged 3-class retention. |
| `07_step2_tfidf_and_domain_features.ipynb` | **v1 Step 2:** Split Word TF-IDF, raw `char_wb (3,5)`, and 21 domain/`sample_io` features. |
| `08_step3_dense_embeddings_and_hybrid.ipynb` | **v1 Step 3:** Head+Tail `BAAI/bge-base-en-v1.5` embedding extraction and sparse+dense fusion. |
| `09_step4_medium_collapse_and_ordinal.ipynb` | **v1 Step 4:** Class-weight audit, Frank & Hall 3-class ordinal modeling, and inner-CV threshold tuning. |
| `10_step5_lightgbm_and_ensembling.ipynb` | **v1 Step 5:** Regularized LightGBM (889-d tree matrix) and nested-CV Linear+GBDT ensembling. |
| `11_step6_shortcut_check_and_final_test.ipynb` | **v1 Step 6:** Website shortcut audit, full-train refit (`42.24 MB` bundle), and one-time 3-class test evaluation. |
| `12_v2_step1_lock_cv_harness.ipynb` | **v2 Step 1:** Lock CV folds and log 3-class Row-0 baselines to `v2_experiment_tracker.csv`. |
| `12_step7_v2_finetune_ordinal_transformer.ipynb` | **v2 Step 7 (WIP):** Markdown-proxy audit and `ModernBERT-base` 3-class ordinal fine-tuning + 3-way meta-ensemble. |

### Reports, Results, and Artifacts

| Directory | Contents |
| --- | --- |
| `reports/` | Markdown reports and comparison plots for v1 `step1`–`step6` and `v2_step1_cv_harness.md`. |
| `results/` | 3-class JSON/CSV metrics (`step1`–`step6`, `e3`/`e4`/`e5`, `exp_lightweight_ordinal_results.json`, `v2_experiment_tracker.csv`, `v2_oof/`). |
| `artifacts/` | Cached Head+Tail BGE embeddings (`train`/`masked`/`test`), locked `v2_cv_folds.{npy,csv}`, OOF `.npz` files, `v2_modernbert/` checkpoints, and git-ignored `step6_final_ensemble_bundle.joblib`. |
| `data/` | Local datasets, processed splits, and TF-IDF features (git-ignored). |
| `research/docs/` | Reference course/research PDFs (Logistic Regression, Embeddings & Dense Retrieval, Training & Evaluation). |

---

## Setup and Usage

Run commands from the `task-prediction/` repository root (Python 3.10+ recommended; verified locally with Python 3.14). There is no pinned `requirements.txt`; install the packages used by the notebooks and scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate

# Core ML, tabular, visualization, and notebook stack
python -m pip install jupyterlab numpy pandas scipy scikit-learn lightgbm matplotlib seaborn joblib

# Dense embeddings (Step 3/6) and neural / transformer experiments (v2)
python -m pip install torch transformers sentence-transformers huggingface_hub

# Optional: only needed to re-download/export raw TACO Parquet shards
python -m pip install datasets pyarrow
```

### Running the Pipeline

1. **If `data/processed/taco_clean_combined.csv` is already present:**
   Launch `jupyter lab` (or VS Code Notebooks) and run notebooks in stage order:
   - Preprocessing & 3-class baselines: `01 → 02 → 03 → 04_TFIDF_logistic_regression / 05_TFIDF_svm → 06_train_val_test_performance_analysis`
   - v1 full-data 3-class pipeline: `06_step1 → 07_step2 → 08_step3 → 09_step4 → 10_step5 → 11_step6`
   - v2 locked CV harness & transformer experiments: `12_v2_step1_lock_cv_harness` → `12_step7_v2_finetune_ordinal_transformer`
2. **To rebuild the base TACO CSV from scratch:**
   ```bash
   python scripts/collect_taco.py
   python scripts/export_taco_csv.py
   python scripts/format_taco_single_line_csv.py
   ```
   Reproducing the augmented combined CSV additionally requires external source files under `data/raw/extra_sources/` (not bundled); run `python scripts/augment_taco_balanced.py --help` before running augmentation.
3. **CLI lightweight ordinal benchmark:**
   ```bash
   python scripts/exp_lightweight_ordinal.py
   ```
4. **Using the v2 CV harness in new 3-class experiments:**
   Import `load_v2_training_data`, `load_v2_folds`, `evaluate_cv_predictions`, and `log_v2_experiment` from `src/v2_cv_harness.py` so every v2 experiment shares the exact `artifacts/v2_cv_folds.npy` splits and logs 3-class OOF predictions into `results/v2_oof/` and `results/v2_experiment_tracker.csv`.

---

## Running the Web App (Backend + Frontend)

### 1. Start the FastAPI Backend

From the repository root:

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `http://localhost:8000/health`
- Interactive API docs: `http://localhost:8000/docs`

### 2. Start the Frontend (`src/`)

Open a second terminal, navigate into `src/`, install dependencies, and start the Vite dev server:

```bash
cd src
npm install
npm run dev
```

- Frontend UI: `http://localhost:3000` (connects to `http://localhost:8000` by default; configurable via `VITE_API_URL` or the in-app **Settings** page).

---

## Reproducibility and Limitations

- **Git-ignored files:** `data/`, `*.joblib`, `*.pkl`, and `*.zip` are excluded by `.gitignore`. A fresh clone requires supplying `data/processed/` (or rebuilding from TACO) and regenerating `artifacts/step6_final_ensemble_bundle.joblib` via notebook `11`.
- **Leakage controls:** Cleaning drops short rows, duplicate descriptions, and conflicting labels before splitting. All v1 Steps 1–6 and v2 experiments fit TF-IDF, scalers, imputers, SVD, and ordinal cutoffs strictly inside training folds, with zero train/test description overlap verified by assertions.
- **No source-held-out split:** Processed TACO CSVs do not contain a `source`/`platform` column, so `GroupKFold` across unseen contest websites is not possible; splits are stratified random.
- **Formatting proxy caveat:** While explicit website names/boilerplate had minimal impact (`−0.0040` CV F1), Markdown backtick/fence syntax in raw descriptions remains skewed toward Easy problems (`−0.0098` CV F1 when stripped) and should be stripped before `char_wb` or transformer tokenization in cross-platform deployments.
