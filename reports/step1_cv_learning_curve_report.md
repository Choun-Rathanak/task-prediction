# Step 1 Report — Clean 5-Fold Cross-Validation, Learning Curves & Data-Retention Experiment

**Notebook:** `notebooks/06_step1_cv_and_learning_curves.ipynb`  
**Metrics Artifact:** `results/step1_cv_results.json`  
**Learning Curve Figure:** `reports/step1_learning_curves.png`  
**Guardrails Verified:** Pre-computed 5-class TF-IDF (`X_train_tfidf.npz`) was **not** used; `TfidfVectorizer` was fitted strictly inside each training fold via `sklearn.pipeline.Pipeline`; the held-out test split (`data/processed/taco_test.csv`) remained **completely untouched** (0 overlapping descriptions verified by assertion).

---

## 1. Clean 5-Fold Cross-Validation Pipeline (Dropped 3-Class, 12,000 Rows)

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 3-class training data (`easy`, `medium`, `hard` — 4,000 rows per class) with `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, stop_words="english")` fitted inside each fold:

| Model | Old Best C (`e3`/`e4`) | CV Best C | Old Single-Split Train F1 | 5-Fold CV Train F1 (mean ± std) | Old Single-Split Val F1 | 5-Fold CV Val F1 (mean ± std) | Δ Val F1 (CV − Old) | Old Train–Val Gap | CV Train–Val Gap | Medium F1 (mean ± std) |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **LogisticRegression** | 1.00 | **0.75** | 0.8160 | 0.8064 ± 0.0022 | 0.6441 | **0.6348 ± 0.0131** | −0.0093 | 0.1719 | 0.1715 ± 0.0146 | 0.5323 ± 0.0197 |
| **LinearSVC** | 0.15 | **0.15** | 0.8054 | 0.8173 ± 0.0027 | 0.6457 | **0.6345 ± 0.0126** | −0.0112 | 0.1596 | 0.1828 ± 0.0145 | 0.5242 ± 0.0184 |

### Per-Class 5-Fold CV Breakdown (Dropped 3-Class)

| Model | Class | Precision (mean ± std) | Recall (mean ± std) | F1 (mean ± std) | Support |
| --- | --- | :---: | :---: | :---: | ---: |
| **LogisticRegression** (`C=0.75`) | Easy | 0.6951 ± 0.0146 | 0.6898 ± 0.0173 | 0.6924 ± 0.0159 | 4,000 |
| **LogisticRegression** (`C=0.75`) | **Medium** | **0.5920 ± 0.0237** | **0.4838 ± 0.0193** | **0.5323 ± 0.0197** | 4,000 |
| **LogisticRegression** (`C=0.75`) | Hard | 0.6255 ± 0.0104 | 0.7445 ± 0.0180 | 0.6798 ± 0.0118 | 4,000 |
| **LinearSVC** (`C=0.15`) | Easy | 0.6859 ± 0.0163 | 0.7000 ± 0.0167 | 0.6929 ± 0.0165 | 4,000 |
| **LinearSVC** (`C=0.15`) | **Medium** | **0.6092 ± 0.0224** | **0.4603 ± 0.0184** | **0.5242 ± 0.0184** | 4,000 |
| **LinearSVC** (`C=0.15`) | Hard | 0.6238 ± 0.0108 | 0.7633 ± 0.0156 | 0.6864 ± 0.0109 | 4,000 |

- **Medium is the clear bottleneck** (~0.524–0.532 F1 vs. ~0.680–0.693 for Easy and Hard), driven by low recall (**46.0%–48.4%**): more than half of true Medium problems are misclassified as Easy or Hard.
- **Models are effectively tied:** Logistic Regression (`0.6348 ± 0.0131`) and LinearSVC (`0.6345 ± 0.0126`) differ by only `0.0003`, well inside the `±0.013` fold standard deviation.

---

## 2. Learning Curve Analysis (`reports/step1_learning_curves.png`)

Across Stratified 5-Fold CV training sizes `[10%, 25%, 50%, 75%, 100%]` (960 → 9,600 training samples/fold):

| Train Size (% / Rows per Fold) | LR Train F1 | LR Val F1 | LR Gap | LinearSVC Train F1 | LinearSVC Val F1 | LinearSVC Gap |
| --- | :---: | :---: | ---: | :---: | :---: | ---: |
| **10%** (960) | 0.9407 ± 0.0079 | 0.5648 ± 0.0083 | 0.3760 | 0.9472 ± 0.0072 | 0.5646 ± 0.0077 | 0.3826 |
| **25%** (2,400) | 0.8919 ± 0.0056 | 0.6019 ± 0.0124 | 0.2901 | 0.9040 ± 0.0068 | 0.6011 ± 0.0106 | 0.3029 |
| **50%** (4,800) | 0.8455 ± 0.0032 | 0.6180 ± 0.0121 | 0.2275 | 0.8599 ± 0.0032 | 0.6167 ± 0.0110 | 0.2432 |
| **75%** (7,200) | 0.8237 ± 0.0026 | 0.6270 ± 0.0099 | 0.1967 | 0.8360 ± 0.0020 | 0.6280 ± 0.0095 | 0.2080 |
| **100%** (9,600) | 0.8064 ± 0.0022 | **0.6348 ± 0.0131** | **0.1715** | 0.8173 ± 0.0027 | **0.6345 ± 0.0126** | **0.1828** |

- **Validation Macro F1 is still rising:** From 75% → 100% of training data (+2,400 samples/fold), Validation Macro F1 still improves by **+0.0079** (LR) and **+0.0065** (LinearSVC), and by **+0.0168 to +0.0178** from 50% → 100%.
- **Train–Val gap is steadily shrinking:** Overfitting drops by more than half from 10% to 100% (`0.3760 → 0.1715` for LR; `0.3826 → 0.1828` for LinearSVC), including another **−0.025** reduction from 75% → 100%.
- **Diagnosis:** Both models still exhibit **meaningful variance** (non-converged curves, ~0.17–0.18 gap) alongside **representation bias** (linear bag-of-words TF-IDF slopes suggest diminishing returns around ~0.65–0.66 with data alone). Adding more data helps now, while richer features are required in Step 2 for a larger jump.

---

## 3. Data-Retention Experiment: Dropped vs. Merged Full-Data 3-Class Split

We compared the current **Dropped 3-Class** training set (12,000 rows: `medium_hard` & `very_hard` removed, `easy` downsampled) against the **Full-Data Merged 3-Class** training set (**23,189 rows**, +93.2% more data, 0 overlap with `taco_val.csv` or `taco_test.csv`):
- `easy` → **Easy (0)**: 7,243 rows (31.23%)
- `medium + medium_hard` → **Medium (1)**: 8,000 rows (34.50%)
- `hard + very_hard` → **Hard (2)**: 7,946 rows (34.27%)
- Class imbalance ratio = **1.1045×** (mild), so `class_weight="balanced"` was applied (a sanity check confirmed `balanced` and `None` are within ±0.0002 Val Macro F1 on both models).

| Dataset Setup | Model | Best C | `class_weight` | Dataset Size | Train Macro F1 | Val Macro F1 | Train–Val Gap | Medium F1 | Fit Time (s/fold) |
| --- | --- | ---: | --- | ---: | :---: | :---: | ---: | :---: | ---: |
| Dropped 3-Class | LogisticRegression | 0.75 | None | 12,000 | 0.8064 ± 0.0022 | 0.6348 ± 0.0131 | 0.1715 | 0.5323 ± 0.0197 | 1.78 |
| **Merged 3-Class** | **LogisticRegression** | **0.75** | **balanced** | **23,189** | **0.7824 ± 0.0021** | **0.6396 ± 0.0058** | **0.1428** | **0.5122 ± 0.0089** | **3.39** |
| Dropped 3-Class | LinearSVC | 0.15 | None | 12,000 | 0.8173 ± 0.0027 | 0.6345 ± 0.0126 | 0.1828 | 0.5242 ± 0.0184 | 1.63 |
| **Merged 3-Class** | **LinearSVC** | **0.20** | **balanced** | **23,189** | **0.8063 ± 0.0026** | **0.6366 ± 0.0071** | **0.1697** | **0.5014 ± 0.0086** | **3.28** |

**Key Trade-Off Observed:**
- **Overall Macro F1 improved** (+0.0047 for LR to `0.6396`; +0.0021 for LinearSVC to `0.6366`) and **Easy F1 jumped +2.8–2.9 points** (`0.692 → 0.722`) by recovering the downsampled `easy` problems.
- **CV stability improved dramatically:** Fold-to-fold Val Macro F1 std dropped by **56%** for LR (`0.0131 → 0.0058`) and **44%** for LinearSVC (`0.0126 → 0.0071`).
- **Overfitting shrank:** The Train–Val gap dropped by **−0.0287** for LR (`0.1715 → 0.1428`) and **−0.0131** for LinearSVC (`0.1828 → 0.1697`).
- **Medium F1 dipped ~2 points** (`0.532 → 0.512` for LR; `0.524 → 0.501` for LinearSVC) — **expected behavior**, because the old dropped dataset artificially removed the `medium_hard` buffer between `medium` and `hard`. Merging `medium + medium_hard` restores the true, contiguous boundary that any real-world classifier must handle.

---

## 4. Plain-English Summary & Recommendation

### 1. Did refitting TF-IDF inside 5-Fold CV change our baseline score or variance?
**Yes.** Fitting `TfidfVectorizer` cleanly inside each fold of 5-Fold CV lowered our estimated Validation Macro F1 by about **1.0 percentage point** compared to the old single validation split (`0.6441 → 0.6348` for Logistic Regression; `0.6457 → 0.6345` for LinearSVC). More importantly, it exposed substantial fold-to-fold variance (**±0.013**, with individual folds ranging from `0.621` to `0.655`), proving that our old single validation split was slightly optimistic and that differences smaller than ~1% cannot be trusted on a single split. Under clean CV, Logistic Regression (`C=0.75`) and LinearSVC (`C=0.15`) are virtually tied (~`0.635`), and the Train–Val gap remains substantial (`0.172–0.183`).

### 2. Does the learning curve show we need more data?
**Yes, in the short term — but data alone won't solve the problem.** On the 12,000-row dataset, Validation Macro F1 is still climbing at 100% of training data (**+0.007–0.008** from 75% → 100%) and the Train–Val gap is still steadily shrinking (down from ~`0.38` at 10% to ~`0.17–0.18` at 100%). That confirms our models are still benefiting from additional examples to curb variance. However, the curve is flattening into diminishing returns around ~`0.64–0.66`, which tells us that linear word-level TF-IDF also hits a **representation ceiling** — we need both our full cleaned dataset **and** stronger engineered features / representations in Step 2.

### 3. Should we switch to the merged full-data 3-class split before moving to Step 2 (feature engineering)?
**Yes — switch to the merged full-data 3-class split now, before starting Step 2.** Keeping all 5 original tiers via `easy`, `medium + medium_hard`, and `hard + very_hard` (without downsampling `easy`) nearly doubles our training set (**12,000 → 23,189 rows**) while making the classification task realistic instead of throwing away 48% of problems. Even though merging removes the artificial gap between `medium` and `hard`, the merged split still **increases overall Val Macro F1** (`0.6396` for LR, `0.6366` for LinearSVC), **cuts the overfitting gap** (`0.1715 → 0.1428` for LR), **cuts CV variance in half** (`±0.0131 → ±0.0058`), and only adds ~1.6 seconds per fold. That tighter `±0.006` CV variance gives us a far cleaner yardstick for judging every feature-engineering experiment in Step 2, where our top priority should be lifting **Medium** recall (`0.466`, F1 `0.512`) using structural, mathematical-constraint, and `sample_io` features.
