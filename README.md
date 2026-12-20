# Software Task Difficulty Prediction

This project prepares a text classification dataset for predicting the difficulty of **competitive programming problems** from their title and description. It uses five ordered classes: `easy`, `medium`, `medium_hard`, `hard`, and `very_hard`. Despite the repository name, the current data describes programming contest problems, not workplace software tickets or development time.

The repository contains data collection, cleaning, TF-IDF features, modeling experiments, a FastAPI inference backend (`backend/`), and a React + Vite frontend (`src/`).

## Data and labels

The main input for the notebooks is `data/processed/taco_clean_combined.csv`. It uses this schema:

| Column | Meaning |
| --- | --- |
| `title` | Problem title |
| `description` | Problem statement |
| `sample_io` | Sample input/output pairs as JSON text |
| `problem_class` | One of the five difficulty names |
| `problem_score` | Integer class ID from 0 to 4 |

| Class | ID |
| --- | ---: |
| `easy` | 0 |
| `medium` | 1 |
| `medium_hard` | 2 |
| `hard` | 3 |
| `very_hard` | 4 |

The data preparation code starts with [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO). The combined dataset used in the saved notebooks also includes real problems from additional competitive programming sources through `scripts/augment_taco_balanced.py`. That script maps source ratings or levels to the five project classes using source-specific thresholds. These mappings are project labels, not a universal difficulty standard.

The saved E1 metadata records **28,987** cleaned problems: **23,189** training, **2,899** validation, and **2,899** test problems. The splits are stratified with `random_state=42`. Those numbers describe the saved local run and may change if the source data or preparation steps change.

## Project structure

| Path | Purpose |
| --- | --- |
| `scripts/collect_taco.py` | Download TACO Parquet shards and save a local Hugging Face dataset. |
| `scripts/export_taco_csv.py` | Export smaller CSVs from the local TACO dataset. |
| `scripts/format_taco_single_line_csv.py` | Format a five-column combined problem CSV. |
| `scripts/augment_taco_balanced.py` | Add problems from locally available extra sources to improve class balance. |
| `scripts/convert_problems_jsonl_to_csv.py` | Convert the optional `problems_data.jsonl` source to CSV. |
| `notebooks/01_data_collection_and_EDA.ipynb` | Inspect class balance, text lengths, samples, duplicates, and text quality. |
| `notebooks/02_data_cleaning_and_preprocessing.ipynb` | Clean text, resolve duplicates and conflicting labels, and create splits. |
| `notebooks/03_TFIDF_feature_extraction.ipynb` | Build and save TF-IDF features from the existing splits. |
| `notebooks/04_TFIDF_SVM.ipynb` | Run E4 SVM selection, comparison, error analysis, and report. |
| `scripts/train_tfidf_svm.py` | Rerun the same E4 experiment from the command line. |
| `results/e4_tfidf_svm_summary.md` | Report-ready table produced from the E4 run. |
| `backend/` | FastAPI inference server (`main.py`, `requirements.txt`, `tracked_tasks.json`) serving the trained TF-IDF + Logistic Regression / Linear SVM models. |
| `src/` | React + Vite frontend web application connected to the FastAPI backend. |
| `data/` | Local downloads, intermediate CSVs, splits, and feature artifacts; ignored by Git. |

## Setup and workflow

Run commands from the repository root. Python 3.10 or newer is recommended; the scripts use modern type annotations. There is currently no pinned dependency file, so install the libraries used by the scripts and notebooks:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyter pandas numpy scipy scikit-learn matplotlib seaborn joblib datasets huggingface_hub pyarrow
```

If you already have `data/processed/taco_clean_combined.csv`, start with the notebooks. Open them with `jupyter lab` and run **01 → 02 → 03 → 04** in order. Notebook 01 inspects the combined CSV; notebook 02 writes cleaned CSVs and split files under `data/processed/`; notebook 03 reads those splits and writes TF-IDF artifacts under `data/features/tfidf/`; notebook 04 trains and evaluates SVMs. The notebooks detect the project root when launched from either the repository root or `notebooks/`.

To build a **base TACO CSV** from the upstream dataset instead, run:

```bash
python scripts/collect_taco.py
python scripts/export_taco_csv.py
python scripts/format_taco_single_line_csv.py
```

`collect_taco.py` downloads the upstream data, which can take considerable disk space and network time. The formatter can read the saved `data/BAAI-TACO` dataset. Reproducing the **augmented** 29,029-row combined input shown in the notebooks additionally requires the external source files under `data/raw/extra_sources/` and, where used, `data/problems_data.csv`. These files are not bundled with the repository; inspect `python scripts/augment_taco_balanced.py --help` and the source reader in that script before running it. A fresh base TACO run is therefore not expected to reproduce the saved augmented counts exactly.

## Feature extraction

Notebook 03 combines `title` and `description`, then fits a `TfidfVectorizer` **only on the training split**. It uses up to 10,000 unigram and bigram features and transforms validation and test with that same fitted vectorizer. `sample_io` is reserved for possible later work. `problem_score` is excluded from the input because it directly encodes the target class.

Its saved artifacts are `tfidf_vectorizer.joblib`, `X_{train,val,test}_tfidf.npz`, `y_{train,val,test}.npy`, and `tfidf_metadata.json` in `data/features/tfidf/`. These are features and labels for future modeling, **not a trained classifier**. The cleaned splits and label mapping are in `data/processed/`.

## E4: TF-IDF + SVM

Notebook 04 and the CLI use those saved features directly. The six LinearSVC configurations use `C ∈ {0.1, 1, 10}` and `class_weight ∈ {None, balanced}`. Validation macro-F1 selects the final configuration (ties: QWK, then smaller C). The final model is fitted on train only and evaluated on the test split once. The optional RBF run times a 2,000-row pilot, using train-only TruncatedSVD if a full sparse fit is estimated to take too long.

```bash
python scripts/train_tfidf_svm.py --run-rbf
python scripts/train_tfidf_svm.py --features-dir data/features/tfidf --out-dir data/models/tfidf_svm --seed 42 --run-rbf
```

Outputs are in `data/models/tfidf_svm/`; see `results/e4_tfidf_svm_summary.md` for the observed validation/test table. The stratified random split is **not source-held-out**, so the reported scores do not establish performance on unseen sources.

In the saved run, all six linear configurations converged. `C=0.1`, `class_weight="balanced"` won validation macro-F1. Its train/validation/test macro-F1 was **0.6657 / 0.4530 / 0.4411**, and accuracy was **0.6925 / 0.5074 / 0.4988**. The optional RBF model used train-only 300-component SVD after its sparse pilot estimated about 233 seconds for a full fit. Its train/validation/test macro-F1 was **0.7401 / 0.4711 / 0.4623**, and accuracy was **0.7527 / 0.5074 / 0.5012**. Its validation macro-F1 gain was **0.0181**; its final fit took about 48 seconds versus under 1 second for linear. These results describe one split, so a small gain should be treated cautiously.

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

## Reproducibility notes

- `data/` is excluded by `.gitignore`, so a fresh clone needs the source data or separately supplied processed files.
- Cleaning removes very short rows, conflicting labels for identical normalized descriptions, and duplicate descriptions before splitting. It checks for description overlap between splits.
- The split is stratified random, not a source-held-out or chronological evaluation. Results from future models should be reported on the held-out split with this limitation in mind.
- E4 scores come from the saved local run and should be regenerated when the E2 features change.
