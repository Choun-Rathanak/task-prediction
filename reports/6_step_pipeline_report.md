# 6-Step Machine Learning Pipeline Report
## Predicting Algorithmic Task Difficulty (`Easy`, `Medium`, `Hard`)

This report explains our Year 4 Machine Learning final project in plain English, organized around our **6-step pipeline diagram**. Every table, number, and chart below comes directly from verified repository outputs (`results/pipeline_summary.json`) and our executed walkthrough notebook (`notebooks/6_step_pipeline_walkthrough.ipynb`).

In **Steps 05 & 06**, we compare our **two final models** head-to-head using clear names that show the core linear model inside each ensemble:
- **Logistic Regression Ensemble (LR + LightGBM)** (`v2_base_ensemble_ordinal`) — 70% Ordinal Logistic Regression + 30% Ordinal LightGBM
- **Linear SVM Ensemble (Linear SVM + MLP)** (`v2_opt2_gte15b_ens_simplex`) — ~28% Calibrated Ordinal LinearSVC + ~72% 3-Seed TensorFlow/Keras MLP

---

## Diagram-to-Project Mapping (Honest Overview)

Our generic 6-step slide diagram uses **task-duration regression** wording (predicting continuous hours/minutes). However, our actual repository solves **3-class difficulty classification** (`Easy = 0`, `Medium = 1`, `Hard = 2`) on competitive programming problems from **BAAI/TACO** plus augmented contest sources.

Instead of inventing fake duration numbers, we keep every label, feature, model, and metric 100% faithful to the real repository. Where the diagram says *"regression algorithms"*, our project still connects directly to regression concepts through **Logistic Regression** and **Frank & Hall 2-threshold ordinal modeling**, which predicts two ordered probabilities — `p1 = P(y >= 1)` (*at least Medium*) and `p2 = P(y >= 2)` (*Hard*) — just like thresholded ordinal regression.

| Step | Original Diagram Label | Diagram Description | What Our Repo Actually Does | Reusable Component |
| --- | --- | --- | --- | --- |
| **STEP 01** | **Data Collection** | Gather historical task completion records. | Load 29,029 combined competitive programming problems → **23,189 merged 3-class training rows** (`Easy=0`, `Medium=1`, `Hard=2`); keep `taco_test.csv` (`2,494` rows) strictly locked. | `src/pipeline_6step/step01_data_collection.py` |
| **STEP 02** | **Data Preprocessing** | Clean data and handle missing values. | Drop 42 noisy/conflicting/duplicate rows upstream, handle `1,647` empty `sample_io` (`[]`) safely, and strip website/Markdown/LaTeX shortcuts while preserving math constraints. | `src/pipeline_6step/step02_data_preprocessing.py` |
| **STEP 03** | **Feature Engineering** | Extract relevant task features. | Combine **40 domain & constraint features**, **`18,744` pruned Word+Char TF-IDF features** (fit strictly on train folds), and **3,328-d cached dense embeddings** (`BGE` + `Qwen3` + `gte-Qwen2-1.5B`). | `src/pipeline_6step/step03_feature_engineering.py` |
| **STEP 04** | **Dataset Splitting** | Divide data into training, validation, and testing sets. | Use the locked **5-fold Stratified CV** split (`artifacts/v2_cv_folds.npy`, `0` train/val overlap) and keep `taco_test.csv` (`2,494` rows, `0` description overlap) completely untouched during CV. | `src/pipeline_6step/step04_dataset_splitting.py` |
| **STEP 05** | **Model Selection** | Choose suitable regression algorithms. | Compare our two final 2-threshold ordinal ensembles strictly on 5-fold CV: **Logistic Regression Ensemble (LR + LightGBM)** vs. **Linear SVM Ensemble (Linear SVM + MLP)**. | `src/pipeline_6step/step05_model_selection.py` |
| **STEP 06** | **Model Training** | Train algorithms to learn task duration patterns. | Train leak-free 5-fold CV models to learn **algorithmic difficulty patterns**, tune ordinal cutoffs inside inner folds, and compare Macro F1, Medium F1, QWK, Severe ±2 Error, and Train–Val gap. | `src/pipeline_6step/step06_model_training.py` |

![6-Step Pipeline Overview](assets/fig_00_6step_pipeline_overview.png)

---

## STEP 01 — Data Collection

### 1. What this step does
Gathers historical competitive programming problems and groups them into three ordered difficulty levels (`Easy = 0`, `Medium = 1`, `Hard = 2`) for training while keeping the held-out test file sealed.

### 2. Everyday analogy
Think of gathering past exam questions with their official difficulty ratings into a study binder while locking the real final exam in a sealed envelope.

### 3. What we actually did in this repo
- Started from the cleaned multi-source pool `data/processed/taco_clean_combined.csv` (`29,029` rows, 5 core columns: `title`, `description`, `sample_io`, `problem_class`, `problem_score`).
- Merged the 5 raw difficulty labels (`easy`, `medium`, `medium_hard`, `hard`, `very_hard`) into **3 balanced ordered classes** so no usable problems were thrown away:
  - **Easy (`0`)** ← `easy`
  - **Medium (`1`)** ← `medium` + `medium_hard`
  - **Hard (`2`)** ← `hard` + `very_hard`
- Reconstructed the exact **`23,189`-row training dataset** via `src/v2_cv_harness.py` (`load_v2_training_data`), using `taco_train.csv` (`19,946` rows) plus 80% of the extra non-overlapping Easy problems outside `taco_preprocessed.csv` — **without ever opening `taco_test.csv` or `taco_val.csv`**.

### 4. Visual walkthrough
![STEP 01: Data Collection](assets/fig_01_data_collection.png)

- **Left chart:** All three training classes are well balanced (`31.2%` Easy, `34.5%` Medium, `34.3%` Hard), avoiding severe class-imbalance skew.
- **Right chart:** Problem descriptions grow noticeably longer as difficulty rises — median length climbs from **`171` words** (Easy) to **`192` words** (Medium) to **`259` words** (Hard).
- **Top banner note:** There are **`0` NaN nulls** across the 5 core columns, while **`1,647` rows (`7.1%`)** store an empty JSON list (`"[]"`) in `sample_io`, which we handle cleanly in Step 02.

### 5. Real numbers from our data

| Difficulty Tier | Class ID | Merged Raw Labels | Train Rows (`N = 23,189`) | Train Share | Median Desc Words | P90 Desc Words | Locked Test Rows (Read-Only) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Easy** | `0` | `easy` | 7,243 | 31.23% | 171 | 345 | 500 (20.05%) |
| **Medium** | `1` | `medium`, `medium_hard` | 8,000 | 34.50% | 192 | 368 | 1,000 (40.10%) |
| **Hard** | `2` | `hard`, `very_hard` | 7,946 | 34.27% | 259 | 385 | 994 (39.86%) |
| **Total** | — | 5 raw tiers | **23,189** | **100.00%** | **209** | **373** | **2,494 (100.00%)** |

### 6. One common mistake we avoided
**Throwing away data or peeking at the test set.** Earlier baselines (`e3`/`e4`) discarded `medium_hard` and `very_hard` and trained on only `12,000` rows, hurting generalization. Merging all 5 tiers into 3 classes nearly doubled training size to `23,189` while keeping `taco_test.csv` strictly untouched.

### 7. Usable component
File: `src/pipeline_6step/step01_data_collection.py`

```python
from src.pipeline_6step.step01_data_collection import load_training_dataset, audit_training_dataset

train_df, _ = load_training_dataset(load_bge=False, extract_numeric=True)
audit = audit_training_dataset(train_df)
print(audit["n_train_rows"], audit["class_distribution"])
```

---

## STEP 02 — Data Preprocessing

### 1. What this step does
Removes broken, conflicting, and duplicate records, handles missing sample I/O gracefully, and strips website/Markdown/LaTeX formatting shortcuts without erasing mathematical meaning.

### 2. Everyday analogy
Think of erasing publisher watermarks and page headers from practice worksheets so a student learns how to solve the math instead of guessing the answer from the font style.

### 3. What we actually did in this repo
- Upstream quality filtering on `taco_clean_combined.csv` (`29,029` rows) dropped **`3` ultra-short rows** (`<20` description chars or `<2` title chars), **`13` conflicting-label rows**, and **`26` exact duplicate descriptions**, leaving **`28,987` unique clean problems**.
- Ran the stateless v2 text cleaner `clean_text_for_tfidf` (from `src/v2_features.py`) on `title_raw` and `description_raw`, removing platform section dividers (`-----Input-----`), Markdown code fences (```` ``` ````), inline backticks (`` `code` ``), `[IMAGE]` placeholders, HTML tags, and raw LaTeX backslashes (`\le`, `\sum`, `\oplus`), while explicitly keeping math operators (`<=`, `>=`, `^`) and numeric bounds (`10^5`, `1e9`).
- Parsed empty `sample_io` strings (`"[]"`, `1,647` rows) cleanly as `0` samples / `0.0` average lengths rather than crashing or creating `NaN`s.

### 4. Visual walkthrough
![STEP 02: Data Preprocessing](assets/fig_02_preprocessing.png)

- **Top bar chart:** Shows how widespread website formatting shortcuts were in raw descriptions — especially platform section headers (`7,065` rows, `30.5%`), inline backticks (`1,670` rows, `7.2%`), and LaTeX commands (`1,542` rows, `6.7%`) — and confirms every one drops to **`0`** after cleaning.
- **Bottom before/after card:** A real training example (**Row #166 — "Moamen and XOR", Medium**) showing LaTeX escape tokens (`\&`, `\oplus`) cleaned away while crucial mathematical expressions (`2^k`, `>=`, `a_1`) stay intact.

### 5. Real numbers from our data

| Preprocessing Check (`N = 23,189` Train Rows) | Before Cleaning | Share of Train | After Cleaning |
| --- | ---: | ---: | ---: |
| Platform section headers (`-----Section-----`) | 7,065 rows | 30.47% | **0** |
| Inline backticks (`` `code` ``) | 1,670 rows | 7.20% | **0** |
| Empty `sample_io` (`"[]"` → handled as zero counts) | 1,647 rows | 7.10% | **0 NaNs** |
| LaTeX commands (`\le`, `\sum`, `\oplus`, ...) | 1,542 rows | 6.65% | **0** |
| Markdown code fences (```` ``` ````) | 1,243 rows | 5.36% | **0** |
| Placeholder `[IMAGE]` tokens | 928 rows | 4.00% | **0** |
| HTML tags (`<p>`, `<br>`, ...) | 2 rows | 0.01% | **0** |
| **Total rows modified by `clean_text_for_tfidf`** | **14,299 rows** | **61.66%** | **0 NaNs / 0 empty** |

- **Verified Repo Shortcut Audits:** Stripping explicit contest names/boilerplate across `5,603` rows (`24.16%`) changed v1 ensemble CV Macro F1 by only **`-0.0040`**, while the secondary Markdown-proxy audit (`artifacts/v2_modernbert/section0_markdown_audit.json`, `8,749` rows / `37.73%`) showed a **`-0.0098`** CV Macro F1 shift — confirming why stripping formatting shortcuts is essential for fair cross-platform generalization.

### 6. One common mistake we avoided
**Letting models cheat on website formatting shortcuts (or over-cleaning away math).** Naive text cleaners strip punctuation and numbers (`10^5`, `<=`, `998244353`), which destroys key difficulty clues; conversely, leaving Markdown headers untouched lets models memorize which website hosts easier problems. Our stateless cleaner avoids both traps and leaks zero dataset statistics.

### 7. Usable component
File: `src/pipeline_6step/step02_data_preprocessing.py`

```python
from src.pipeline_6step.step02_data_preprocessing import preprocess_training_frame, validate_preprocessed_frame

prep_df = preprocess_training_frame(train_df, use_cached_clean=True)
check = validate_preprocessed_frame(prep_df)
print(check)  # {'passed': True, 'n_rows': 23189, 'null_title_clean': 0, ...}
```

---

## STEP 03 — Feature Engineering

### 1. What this step does
Converts every raw and cleaned problem into three complementary numeric representations: handcrafted domain/constraint signals, sparse Word+Char TF-IDF frequencies, and frozen dense semantic embeddings.

### 2. Everyday analogy
Think of estimating how hard a recipe is from three clues together: counting ingredients and cooking steps (domain numbers), scanning for specialized techniques (TF-IDF keywords), and reading an expert chef's summary of the dish (dense embeddings).

### 3. What we actually did in this repo
- **40 Domain & Constraint Features (`src/v2_features.py`):** Loaded `34` cached row-wise features (`artifacts/v2_train_domain_features.csv`) plus `6` Step 5A interaction features (`0` dropped at `|corr| > 0.95`), capturing length/density (`desc_word_count`, `desc_chars_per_word`), math operators (`<=`, `>=`, `^`, `sum`), sample I/O structure (`avg_input_lines`, `io_char_ratio`), algorithmic topic cues (`algo_graph_tree`, `algo_dp_prob`, `algo_queries_ds`), modulo indicators (`10^9+7`, `998244353`, `has_any_mod`), and modulo-free constraint bounds (`max_constraint_log10`, `10^5` / `10^9–10^18` buckets).
- **Sparse Word + Character TF-IDF (`build_tfidf_transformer`):** Separate `title` word `(1,2)`, `description` word `(1,2)`, and `description` `char_wb (3,5)` vectorizers (`18,744` pruned columns on Fold-0 training rows; fit strictly inside training folds).
- **3,328-d Frozen Dense Embeddings (`artifacts/train_*.npy`):** Loaded three L2-normalized encoders cached for all `23,189` training rows:
  - `BAAI/bge-base-en-v1.5` (`768`-d, Head 300 + Tail 200 tokens)
  - `Qwen/Qwen3-Embedding-0.6B` (`1,024`-d, instruction-prompted, 1,024-token context)
  - `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (`1,536`-d, instruction-prompted, 1,024-token context)

### 4. Visual walkthrough
![STEP 03: Feature Engineering](assets/fig_03_feature_engineering.png)

- **Left panel:** Summarizes the three feature families side-by-side (`40` domain features, `18,744` pruned TF-IDF features, `3,328`-d multi-encoder embeddings) and shows how every fitted transformation stays inside training folds.
- **Right panel:** Ranks the **top 10 numeric domain features** by Spearman rank correlation (`ρ`) with ordered difficulty (`Easy=0 → Medium=1 → Hard=2`). Longer descriptions (`+0.256`), graph/tree terms (`+0.219`), DP/probability terms (`+0.207`), and modulo cues (`+0.194`, `+0.181`) rise steeply with difficulty, while multi-testcase boilerplate (`io_multi_testcase`, `-0.125`) appears more often in Easy problems.

### 5. Real numbers from our data

| Top Numeric Domain Feature | Spearman `ρ` | Easy Mean | Medium Mean | Hard Mean | Plain-English Intuition |
| --- | ---: | ---: | ---: | ---: | --- |
| `desc_word_count` | `+0.2562` | 183.8 | 202.0 | 254.7 | Harder problems specify more rules & edge cases |
| `algo_graph_tree` | `+0.2187` | 0.062 | 0.229 | 0.440 | Tree/graph vocabulary surges 7× from Easy to Hard |
| `algo_dp_prob` | `+0.2069` | 0.041 | 0.124 | 0.214 | DP, subsequences & expected value signal harder tasks |
| `mod_word_count` | `+0.1940` | 0.053 | 0.139 | 0.285 | Counting/combinatorics problems ask for modulo answers |
| `avg_input_lines` | `+0.1904` | 3.573 | 4.204 | 5.706 | Complex inputs (graphs, queries) take more lines |
| `has_any_mod` | `+0.1814` | 0.017 | 0.057 | 0.131 | `10^9+7` or `998244353` occurs 7.7× more often in Hard |
| `count_le` | `+0.1606` | 2.749 | 3.125 | 4.386 | More `<=` bounds mean richer constraint systems |
| `has_mod_998244353` | `+0.1574` | 0.001 | 0.009 | 0.059 | NTT prime `998244353` strongly signals Hard problems |
| `algo_queries_ds` | `+0.1271` | 0.087 | 0.160 | 0.245 | Segment-tree / range-query cues grow with difficulty |
| `io_multi_testcase` | `-0.1246` | 0.243 | 0.170 | 0.124 | Simple multi-testcase drills skew slightly Easier |

### 6. One common mistake we avoided
**Global scaling or TF-IDF fitting before splitting.** Fitting `StandardScaler`, `SimpleImputer`, `TfidfVectorizer`, or `PCA` across all `23,189` rows would leak validation vocabulary and mean/variance statistics into training. Our pipeline fits every transformer strictly inside each training fold, and applies `log1p` only to non-negative heavy-tailed counts (never to `max_constraint_log10`, whose sentinel `-1.0` would produce `-inf`).

### 7. Usable component
File: `src/pipeline_6step/step03_feature_engineering.py`

```python
from src.pipeline_6step.step03_feature_engineering import (
    load_or_extract_domain_features, load_cached_embeddings, build_tfidf_transformer
)

dom_df, dom_cols, _ = load_or_extract_domain_features(include_interactions=True)
embs, emb_meta = load_cached_embeddings(("bge", "qwen3", "gte15b"))
tfidf_pipe = build_tfidf_transformer(pruned=True)  # fit strictly on train folds
```

---

## STEP 04 — Dataset Splitting

### 1. What this step does
Divides the `23,189` training problems into **5 locked, class-balanced folds** so every model is evaluated fairly on the exact same rotations, while keeping `taco_test.csv` (`2,494` rows) locked away.

### 2. Everyday analogy
Think of taking 5 rotating practice exams — each with the exact same mix of Easy, Medium, and Hard questions — while keeping the real final exam sealed until the very end.

### 3. What we actually did in this repo
- Loaded the repository's deterministic locked split file `artifacts/v2_cv_folds.npy` (SHA-256 `77867d2b8724bc14...`, `random_state = 42`) via `src/v2_cv_harness.py`.
- Verified **exact stratification** across all 5 folds (`18,551` train / `4,638` val rows in Folds 0–3; `18,552` / `4,637` in Fold 4), where every class count differs by **at most 1 problem** across folds.
- Ran explicit zero-leakage assertions verifying `0` index overlap across folds, `0` duplicate descriptions across train/val inside any fold, and `0` normalized-description overlap against read-only `data/processed/taco_test.csv`.

### 4. Visual walkthrough
![STEP 04: Dataset Splitting](assets/fig_04_dataset_splitting.png)

- **Left schematic:** Shows the 5 CV rotations — every problem serves as validation exactly once (amber block) and training four times (blue blocks) — while `taco_test.csv` sits inside a separate dashed slate-gray **Locked Test Vault**.
- **Right stacked bars:** Confirms every single fold holds the exact same Easy (`1,448–1,449`), Medium (`1,600`), and Hard (`1,589–1,590`) balance.

### 5. Real numbers from our data

| Fold | Val Easy (0) | Val Medium (1) | Val Hard (2) | Val Total | Train Total | Index Overlap | Text Overlap |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Fold 0** | 1,449 | 1,600 | 1,589 | 4,638 | 18,551 | 0 | 0 |
| **Fold 1** | 1,449 | 1,600 | 1,589 | 4,638 | 18,551 | 0 | 0 |
| **Fold 2** | 1,449 | 1,600 | 1,589 | 4,638 | 18,551 | 0 | 0 |
| **Fold 3** | 1,448 | 1,600 | 1,590 | 4,638 | 18,551 | 0 | 0 |
| **Fold 4** | 1,448 | 1,600 | 1,589 | 4,637 | 18,552 | 0 | 0 |
| **Locked `taco_test.csv`** | 500 | 1,000 | 994 | **2,494** | *(untouched)* | **0** | **0** |

### 6. One common mistake we avoided
**Comparing models on different random splits or tuning on `taco_test.csv`.** A single random 80/20 split can swing Macro F1 by `±0.01`, making worse models look better by luck. Locking `v2_cv_folds.npy` guarantees apples-to-apples comparisons across all `55` logged experiments in `results/v2_experiment_tracker.csv`.

### 7. Usable component
File: `src/pipeline_6step/step04_dataset_splitting.py`

```python
from src.pipeline_6step.step04_dataset_splitting import load_locked_cv_splits, verify_zero_leakage

folds, splits, dist_df = load_locked_cv_splits(prep_df)
audit = verify_zero_leakage(prep_df, folds, check_test_overlap_readonly=True)
assert audit["passed"] and audit["train_vs_test_description_overlap"] == 0
```

---

## STEP 05 — Model Selection

### 1. What this step does
Compares our **two final models** head-to-head on the exact same locked 5-fold CV benchmark to pick the strongest, best-calibrated model before any final test evaluation.

### 2. Everyday analogy
Think of putting our two finalists — a fast **Logistic Regression** team and a stronger **Linear SVM** team — through the exact same 5 rotating practice exams to see which one scores higher and makes fewer huge mistakes.

### 3. What we actually did in this repo
- Compared our two best 2-threshold ordinal ensembles (`p1 = P(y >= 1)` for *at least Medium* and `p2 = P(y >= 2)` for *Hard*) strictly on the locked 5-fold CV split (`results/v2_experiment_tracker.csv`):
  1. **Logistic Regression Ensemble (LR + LightGBM)** (`v2_base_ensemble_ordinal`) — **70% Ordinal Logistic Regression + 30% Ordinal LightGBM** using Word+Char TF-IDF, 21 numeric features, and 1 dense encoder (`BAAI/bge-base-en-v1.5`), with locked ordinal cutoffs `(0.58, 0.42)`.
  2. **Linear SVM Ensemble (Linear SVM + MLP)** (`v2_opt2_gte15b_ens_simplex`) — Platt-calibrated non-negative blend combining **~28% Calibrated Ordinal LinearSVC + ~72% 3-Seed TensorFlow/Keras MLP** using pruned clean TF-IDF, 40 domain features, and all 3 dense encoders (`BGE-base`, `Qwen3-0.6B`, `gte-Qwen2-1.5B`), with locked ordinal cutoffs `(0.50, 0.48)`.
- Selected the winner strictly on **5-fold CV Macro F1, Medium F1, QWK, Severe ±2 Error Rate, and Train–Val Gap** — never on `taco_test.csv`.

### 4. Visual walkthrough
![STEP 05: Model Selection](assets/fig_05_model_selection.png)

- **Left chart (Core Quality Metrics on 5-Fold CV):** **Linear SVM Ensemble (Linear SVM + MLP)** beats **Logistic Regression Ensemble (LR + LightGBM)** on every single quality metric — lifting **CV Macro F1** from `0.6739 → 0.6912` (**`+1.73 pp`**), **Medium F1** from `0.5538 → 0.5766` (**`+2.28 pp`**), and **QWK** from `0.6893 → 0.7168` (**`+2.75 pp`**).
- **Right chart (Error & Overfitting Control — Lower is Better):** **Linear SVM Ensemble (Linear SVM + MLP)** cuts **Severe Easy↔Hard (±2) errors by 32.6%** (`2.79% → 1.88%`) and **cuts the Train–Val overfitting gap by more than half** (`20.29 pp → 8.92 pp`).

### 5. Real numbers from our data (Strictly 5-Fold CV — `results/v2_experiment_tracker.csv`)

| Model (5-Fold CV Only) | Core Linear Model | Val Macro F1 | ± Std | Medium F1 | QWK | Severe ±2 Err | Train–Val Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Linear SVM Ensemble (Linear SVM + MLP)** | **Linear SVM** | **0.6912** | 0.0108 | **0.5766** | **0.7168** | **1.88%** | **0.0892** |
| Logistic Regression Ensemble (LR + LightGBM) | Logistic Regression | 0.6739 | 0.0047 | 0.5538 | 0.6893 | 2.79% | 0.2029 |

### 6. One common mistake we avoided
**Treating Easy / Medium / Hard as unordered labels and ignoring Medium-class collapse.** Both final models use Frank & Hall 2-threshold ordinal modeling to respect the natural order `Easy < Medium < Hard`, and pair it with inner-CV cutoffs `(t1, t2)` to rescue Medium F1 while keeping extreme Easy↔Hard jumps low.

### 7. Usable component
File: `src/pipeline_6step/step05_model_selection.py`

```python
from src.pipeline_6step.step05_model_selection import create_model, get_curated_model_comparison

clf = create_model("svm_ordinal", C=0.06)  # supports lr_ordinal, svm_ordinal, lgb_ordinal, mlp_ordinal
cv_table = get_curated_model_comparison()  # returns our 2-model head-to-head CV comparison
print(cv_table[["model_label", "family", "val_macro_f1", "qwk", "severe_err_pct"]])
```

---

## STEP 06 — Model Training

### 1. What this step does
Trains models inside a leak-free 5-fold CV loop (fitting scalers, projections, weights, and ordinal cutoffs strictly on training folds), then compares errors, per-class F1, and overfitting gaps for our **two final models**.

### 2. Everyday analogy
Think of grading all 5 mock exams honestly for both finalists, inspecting exactly which difficulty levels get confused, and verifying that the winning model generalizes cleanly instead of memorizing practice answers.

### 3. What we actually did in this repo
- Loaded and audited the verified 5-fold OOF predictions from disk for both final models on the exact same `23,189` rows:
  - **Logistic Regression Ensemble (LR + LightGBM)** (`results/v2_oof/v2_base_ensemble_ordinal_cumul_oof.npy`, locked cutoffs `t1 = 0.58`, `t2 = 0.42`)
  - **Linear SVM Ensemble (Linear SVM + MLP)** (`results/v2_oof/v2_opt2_gte15b_ens_simplex_cumul_oof.npy`, locked cutoffs `t1 = 0.50`, `t2 = 0.48`)
- Verified both models against their separate **historical read-only held-out test benchmarks** (`N = 2,494`, never used for tuning): `results/step6_final_test_results.json` and `results/v2_opt2_final_test_results.json`.
- Also included a live **`FAST_DEMO = True`** 5-fold CV run inside the walkthrough notebook (`run_leakfree_cv_experiment`) so anyone can verify our leak-free training loop end-to-end in ~12 seconds on a laptop.

### 4. Visual walkthrough
![STEP 06: Model Training](assets/fig_06_model_training.png)

- **Left (Linear SVM Ensemble — 5-Fold OOF Confusion Matrix):** Strong diagonal recall (`75.5%` Easy, `57.3%` Medium, `74.7%` Hard). Almost every mistake lands on an **adjacent** tier, while extreme corner ±2 errors are tiny (`245` Easy→Hard and `194` Hard→Easy out of `23,189`, just **`1.89%`** at locked cutoffs).
- **Middle (Per-Class F1 — LR vs. Linear SVM):** **Linear SVM Ensemble (Linear SVM + MLP)** outperforms **Logistic Regression Ensemble (LR + LightGBM)** on **all three classes**: Easy (`0.759 → 0.779`), Medium (`0.552 → 0.576`, **`+2.4 pp`**), and Hard (`0.712 → 0.723`).
- **Right (Generalization Control — Train vs. Val Gap):** **Logistic Regression Ensemble (LR + LightGBM)** has a wider `0.203` gap (`0.877` Train vs. `0.674` Val), whereas **Linear SVM Ensemble (Linear SVM + MLP)** cuts the overfitting gap by more than half to **`0.089`** (`0.780` Train vs. `0.691` Val) while scoring `+1.73 pp` higher on validation.

![STEP 06: Logistic Regression Ensemble Confusion Matrix](assets/fig_06b_lr_confusion_matrix.png)

- **Logistic Regression Ensemble — 5-Fold OOF Confusion Matrix (Same Style):** Achieves solid Easy (`74.8%`) and Hard (`74.8%`) recall, but loses ground on Medium (`53.2%` vs. `57.3%` for Linear SVM Ensemble) and makes **`671` severe ±2 errors** (`378` Easy→Hard + `293` Hard→Easy = **`2.89%`**, compared to `439` / **`1.89%`** for Linear SVM Ensemble).

![STEP 06: One-Time Held-Out Test Comparison](assets/fig_06c_heldout_test_comparison.png)

- **Held-Out Test Comparison (`taco_test.csv`, `N = 2,494`, Read-Only One-Time Benchmark):** Side-by-side held-out test confusion matrices and headline metrics show **Linear SVM Ensemble (Linear SVM + TensorFlow MLP)** outperforming **Logistic Regression Ensemble (LR + LightGBM)** on **Test Acc** (`0.6636 → 0.6676`), **Test Macro F1** (`0.6616 → 0.6716`), **Medium F1** (`0.5730 → 0.5852`, Medium recall `52.4% → 56.0%`), and **QWK** (`0.6577 → 0.6766`), while cutting severe Easy↔Hard (±2) mistakes by **39.7%** (`58 → 35` problems, `2.33% → 1.40%`).

### 5. Real numbers from our data

#### Unified 5-Model Train / Val / Test Comparison (`N = 23,189` Train / 5-Fold CV / `N = 2,494` Held-Out Test)

| Model | Train Acc. | Val. Acc. | Test Acc. | Macro-F1 | Gap (Tr, Te) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Hybrid Ordinal LR)* | 0.7843 | 0.6701 | 0.6492 | 0.6481 | 0.1352 |
| **LightGBM** *(Standalone Ordinal LightGBM)* | 0.9838 | 0.6547 | 0.6447 | 0.6467 | 0.3390 |
| **Linear SVM** *(Calibrated Ordinal LinearSVC)* | 0.7588 | 0.6776 | 0.6608 | 0.6614 | 0.0980 |
| **Logistic Regression Ensemble** *(LR + LightGBM)* | 0.8584 | 0.6746 | 0.6636 | 0.6616 | 0.1948 |
| **Linear SVM Ensemble** *(LinearSVC + 3-Seed TensorFlow MLP)* | **0.7648** | **0.6876** | **0.6676** | **0.6716** | **0.0972** |

*\*All five models above are evaluated on the exact same `23,189`-row training set, 5-fold CV (`Val. Acc.`), and one-time held-out `taco_test.csv` (`N = 2,494`). `Macro-F1` reports held-out Test Macro-F1 and `Gap (Tr, Te)` reports `Train Acc. − Test Acc.` (lower indicates less overfitting). For reference, the earlier 12k TF-IDF baselines scored: `e3` Logistic Regression (`0.8177 / 0.6460 / 0.6107 / 0.6018 / 0.2071`) and `e4` Linear SVM (`0.8083 / 0.6493 / 0.6195 / 0.6088 / 0.1888`).*

#### Detailed Final Ensemble Diagnostics (5-Fold CV & Held-Out Test)

| Model & Evaluation Scope | Core Linear Model | Train Macro F1 | Eval Macro F1 | Easy F1 | Medium F1 | Hard F1 | QWK | Severe ±2 Err | Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression Ensemble (LR + LightGBM)** — *5-Fold CV* | Logistic Regression | 0.8768 | 0.6739 | 0.7588† | 0.5538 | 0.7122† | 0.6893 | 2.79% | 0.2029 |
| **Linear SVM Ensemble (Linear SVM + MLP)** — *5-Fold CV* | **Linear SVM** | 0.7804 | **0.6912** | **0.7794**† | **0.5766** | **0.7234**† | **0.7168** | **1.88%** | **0.0892** |
| *Logistic Regression Ensemble (LR + LightGBM) — Historical Test (`N = 2,494`)* | *Logistic Regression* | *(CV 0.6739)* | *0.6616* | *0.6735* | *0.5730* | *0.7382* | *0.6577* | *2.33%* | *0.0124‡* |
| *Linear SVM Ensemble (Linear SVM + MLP) — Historical Test (`N = 2,494`)* | ***Linear SVM*** | *(CV 0.6912)* | ***0.6716*** | ***0.7014*** | ***0.5852*** | *0.7281* | ***0.6766*** | ***1.40%*** | *0.0197‡* |

*†Per-class Easy/Hard F1 computed on pooled 5-fold OOF at each model's locked cutoffs: `(0.58, 0.42)` for Logistic Regression Ensemble (pooled Macro F1 = `0.6744`, Medium F1 = `0.5523`, Severe ±2 Err = `2.89%`) and `(0.50, 0.48)` for Linear SVM Ensemble (pooled Macro F1 = `0.6929`, Medium F1 = `0.5758`, Severe ±2 Err = `1.89%`). ‡CV-to-Test Macro F1 gap.*

### 6. One common mistake we avoided
**Overfitting to training data and tuning decision cutoffs on the validation fold.** Tuning `(t1, t2)` on the outer validation fold inflates CV scores artificially. By tuning cutoffs strictly inside inner training splits and controlling model regularization, our winning **Linear SVM Ensemble (Linear SVM + MLP)** more than halves the Train–Val gap compared to the **Logistic Regression Ensemble (LR + LightGBM)** (`0.2029 → 0.0892`) and generalizes cleanly to the historical held-out test set (`0.6716` Macro F1, `1.40%` severe ±2 errors).

### 7. Usable component
File: `src/pipeline_6step/step06_model_training.py`

```python
from src.pipeline_6step.step06_model_training import (
    load_lr_ensemble_cv_oof_diagnostics,
    load_champion_cv_oof_diagnostics,
    run_leakfree_cv_experiment,
)

lr_diag = load_lr_ensemble_cv_oof_diagnostics(y_all, folds)
svm_diag = load_champion_cv_oof_diagnostics(y_all, folds)
print("LR Ensemble CV F1 :", lr_diag["tracker_cv_metrics"]["val_macro_f1"])
print("SVM Ensemble CV F1:", svm_diag["tracker_cv_metrics"]["val_macro_f1"])
```

---

## Mini Glossary (Plain-English Cheat Sheet)

- **TF-IDF (Term Frequency – Inverse Document Frequency):** A classic way to turn text into numbers by giving higher weight to words or character patterns that appear often in one problem but rarely across all problems (e.g., `fenwick`, `998244353`).
- **Dense Embeddings:** Compact lists of numbers (e.g., `768` to `1,536` floats) produced by a pretrained neural language model that capture the *meaning* of a problem even when exact words differ.
- **Stratified K-Fold Cross-Validation (CV):** Splitting the training data into `K` equal parts (`K = 5`) while keeping the exact same Easy/Medium/Hard class ratio in every part, then rotating which part acts as the validation exam.
- **Macro F1:** The unweighted average of the F1 score across all three classes (`Easy`, `Medium`, `Hard`). Unlike plain accuracy, it prevents a model from hiding poor performance on the tricky `Medium` class.
- **QWK (Quadratic Weighted Kappa):** An agreement score from `-1` to `1` for ordered classes that penalizes big jumps (`Easy ↔ Hard`) **four times more** than small adjacent slips (`Easy ↔ Medium`).
- **Ordinal Classification:** Classification where labels have a meaningful order (`Easy < Medium < Hard`). Our 2-threshold Frank & Hall approach predicts `p1 = P(y >= Medium)` and `p2 = P(y >= Hard)` so the model respects that order.
- **Data Leakage:** Accidentally letting validation or test information sneak into training (for example, fitting a scaler, TF-IDF vocabulary, or decision threshold on the whole dataset before splitting).
- **Overfitting:** When a model memorizes quirks of the training set instead of general patterns — visible as a huge gap between Training Macro F1 and Validation Macro F1.

---

## 60-Second Presentation Cheat Sheet

Use one short sentence per step while pointing at the 6-step pipeline diagram:

- **Honest Framing (5s):** *"Our slide diagram shows generic duration regression, and our actual project applies the exact same 6-step discipline to 3-class algorithmic difficulty classification (`Easy`, `Medium`, `Hard`) using ordinal probabilities."*
- **STEP 01 — Data Collection (8s):** *"We merged 5 raw TACO difficulty tiers into 3 balanced classes — `23,189` training problems — while keeping `2,494` test problems locked away."*
- **STEP 02 — Data Preprocessing (9s):** *"We dropped 42 short/conflicting/duplicate records, handled `1,647` empty sample I/Os cleanly, and stripped website headers, backticks, and LaTeX noise across `61.7%` of rows while keeping math constraints intact."*
- **STEP 03 — Feature Engineering (10s):** *"We combined three complementary signals: `40` explicit algorithmic & constraint features, `18,744` pruned Word+Char TF-IDF features fit inside train folds, and `3,328`-d embeddings from three frozen language encoders."*
- **STEP 04 — Dataset Splitting (8s):** *"Every experiment runs on the exact same locked 5-fold Stratified CV split (`v2_cv_folds.npy`) with verified zero fold overlap and zero overlap against `taco_test.csv`."*
- **STEP 05 — Model Selection (10s):** *"Comparing our two final 2-threshold ordinal models on 5-fold CV showed **Linear SVM Ensemble (Linear SVM + MLP)** beats **Logistic Regression Ensemble (LR + LightGBM)** on every metric (`0.6912` vs. `0.6739` Macro F1, `0.7168` vs. `0.6893` QWK)."*
- **STEP 06 — Model Training (10s):** *"Our winning **Linear SVM Ensemble (Linear SVM + MLP)** improves all three classes, cuts severe Easy↔Hard errors from `2.79%` down to `1.88%`, more than halves the Train–Val overfitting gap (`0.203 → 0.089`), and reached `0.6716` Macro F1 (`1.40%` severe errors) vs. `0.6616` (`2.33%`) on the historical held-out test set."*
