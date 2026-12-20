# Step 2 Report — Upgraded TF-IDF & Domain-Specific Numeric / `sample_io` Features

**Notebook:** `notebooks/07_step2_tfidf_and_domain_features.ipynb`  
**Metrics Artifact:** `results/step2_feature_results.json`  
**Ablation Chart:** `reports/step2_ablation_comparison.png`  
**Fairness & Leakage Guardrails:**
- **Dataset:** Exact Step 1 winning split — **Full-Data Merged 3-Class** training set (**23,189 rows**: Easy = 7,243, Medium = 8,000, Hard = 7,946; `class_weight="balanced"`), in identical row order.
- **CV Split:** Exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — Step 1 baseline reproduced within `< 1e-6` (`0.6396` LR / `0.6366` LinearSVC).
- **Pipeline Purity:** All `TfidfVectorizer`, `SimpleImputer(strategy="median")`, `FunctionTransformer(np.log1p)`, and `StandardScaler` steps live inside a single `ColumnTransformer` + `Pipeline`, fitted strictly inside each training fold.
- **Held-Out Test Set:** `data/processed/taco_test.csv` remained **completely untouched** (0 overlapping descriptions verified by assertion).

---

## 1. Engineered Domain Features (Extracted From Raw Pre-Cleaning Text & `sample_io`)

All 21 numeric features were extracted directly from raw `title_raw`, `description_raw`, and `sample_io` *before* regex/TF-IDF cleaning strips math symbols:

| Feature Group | Features | Key Separation Observed (Easy → Medium → Hard) |
| --- | --- | --- |
| **Length (4)** | `title_word_count`, `desc_word_count`, `desc_char_count`, `desc_line_count` | Median `desc_word_count`: **171 → 192 → 259**; median `desc_char_count`: **913 → 1,009 → 1,355** *(Note: `desc_line_count` is `1.0` for >99% of rows because the upstream CSV is single-line formatted).* |
| **Constraint Magnitude (1)** | `max_power_of_10` | Mean exponent rises monotonically: **2.89 → 3.12 → 3.49** (`10^k`, `10**k`, `10^{k}`, `1e9`, explicit powers of 10). |
| **Modulo Indicators (3)** | `has_mod_1e9_7`, `has_mod_998244353`, `mod_word_count` | `has_mod_998244353` rises **~60×** (`0.1% → 0.9% → 5.9%`); `has_mod_1e9_7` rises **4.2×** (`1.7% → 4.7% → 7.2%`); `mod_word_count` rises **5.4×** (`0.053 → 0.139 → 0.285`). |
| **Math Operators (8)** | `count_le`, `count_ge`, `count_lt`, `count_gt`, `count_caret`, `count_percent`, `count_sum`, `count_prod` | `count_le` median **2 → 2 → 4** (mean `2.75 → 3.13 → 4.39`); `count_caret` mean `0.84 → 1.08 → 1.38`. |
| **`sample_io` Structure (5)** | `num_samples`, `avg_input_chars`, `avg_output_chars`, `avg_input_lines`, `avg_output_lines` | Median `avg_input_lines` jumps **1.5 → 2.0 → 4.0** (mean `3.57 → 4.20 → 5.71`); median `avg_input_chars` **17.0 → 22.0 → 23.5**. |

> **Solver Convergence Note:** Raw count/length features (`avg_input_chars`, `desc_line_count`) contain heavy-tailed outliers whose z-scores stall Liblinear's dual solver. Placing `FunctionTransformer(np.log1p)` between `SimpleImputer(strategy="median")` and `StandardScaler()` inside the `ColumnTransformer` (and using primal `LinearSVC(dual=False)`) resolved all convergence warnings cleanly while improving CV score.

---

## 2. Step-by-Step 5-Fold CV Ablation Results (Merged 3-Class, 23,189 Rows)

| Ablation Setup | Model | Best C | Train Macro F1 | Val Macro F1 (mean ± std) | Δ Val vs Step 1 | Train–Val Gap | Medium F1 | Medium Recall | Fit Time (s/fold) |
| --- | --- | ---: | :---: | :---: | ---: | ---: | :---: | :---: | ---: |
| 1. Step 1 Baseline (Combined, `stop_words="english"`) | LogisticRegression | 0.75 | 0.7824 ± 0.0021 | 0.6396 ± 0.0058 | 0.0000 | 0.1428 | 0.5122 ± 0.0089 | 0.4659 ± 0.0099 | 3.30 |
| 1. Step 1 Baseline (Combined, `stop_words="english"`) | LinearSVC | 0.20 | 0.8063 ± 0.0026 | 0.6366 ± 0.0071 | 0.0000 | 0.1697 | 0.5014 ± 0.0086 | 0.4429 ± 0.0073 | 3.19 |
| 2. Split Title+Desc TF-IDF (`stop_words=None`) | LogisticRegression | 0.75 | 0.8511 ± 0.0033 | 0.6387 ± 0.0090 | −0.0009 | 0.2123 | 0.5194 ± 0.0185 | 0.4789 ± 0.0196 | 4.74 |
| 2. Split Title+Desc TF-IDF (`stop_words=None`) | LinearSVC | 0.10 | 0.8307 ± 0.0024 | 0.6343 ± 0.0059 | −0.0023 | 0.1963 | 0.4976 ± 0.0114 | 0.4338 ± 0.0067 | 4.24 |
| 3. Full Step 2 (Split TF-IDF + Numeric & `sample_io`) | LogisticRegression | 0.75 | 0.8454 ± 0.0034 | 0.6440 ± 0.0038 | +0.0044 | 0.2014 | 0.5243 ± 0.0101 | 0.4841 ± 0.0113 | 8.16 |
| 3. Full Step 2 (Split TF-IDF + Numeric & `sample_io`) | LinearSVC | 0.10 | 0.8289 ± 0.0026 | 0.6427 ± 0.0068 | +0.0061 | 0.1862 | 0.5071 ± 0.0133 | 0.4419 ± 0.0130 | 9.28 |
| **4. Full Step 2 + `char_wb (3, 5)` on Raw Desc** | **LogisticRegression** | **0.50** | **0.8478 ± 0.0026** | **0.6649 ± 0.0075** | **+0.0253** | **0.1829** | **0.5449 ± 0.0154** | **0.5059 ± 0.0165** | **35.18** |
| **4. Full Step 2 + `char_wb (3, 5)` on Raw Desc** | **LinearSVC** | **0.10** | **0.8632 ± 0.0026** | **0.6602 ± 0.0061** | **+0.0236** | **0.2031** | **0.5277 ± 0.0148** | **0.4698 ± 0.0185** | **34.43** |

---

## 3. Top Engineered Numeric Feature Weights (Standardized, S3 Logistic Regression, `C=0.75`)

| Rank | Feature | Easy Weight | Medium Weight | Hard Weight | Hard − Easy | Interpretation |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `desc_char_count` | −0.8759 | −0.0055 | **+0.8815** | +1.7574 | Longer, denser statements strongly signal Hard |
| 2 | `desc_word_count` | **+0.6824** | −0.1226 | −0.5598 | −1.2422 | Paired with `desc_char_count`, rewards higher char-per-word math density for Hard |
| 3 | `avg_input_lines` | −0.3700 | −0.0087 | **+0.3787** | +0.7487 | Multi-line test inputs (graphs, queries, matrices) strongly signal Hard |
| 4 | `num_samples` | **+0.3356** | −0.1614 | −0.1742 | −0.5097 | Simpler introductory tasks tend to list more small example cases |
| 5 | `avg_input_chars` | +0.0919 | **+0.1032** | −0.1950 | −0.2869 | Separates Medium vs. Hard alongside `avg_input_lines` |
| 6 | `count_caret` | −0.1787 | +0.0406 | **+0.1380** | +0.3167 | Explicit exponentiation (`^`) pushes away from Easy toward Hard |
| 7 | `has_mod_998244353` | −0.1673 | −0.0054 | **+0.1727** | +0.3400 | NTT-friendly prime (`998244353`) is a high-precision Hard indicator |
| 8 | `avg_output_lines` | +0.1194 | +0.0536 | −0.1730 | −0.2924 | Hard tasks often output a single computed answer/modulo despite multi-line input |
| 9 | `mod_word_count` | −0.1458 | +0.0162 | **+0.1295** | +0.2753 | Modular arithmetic mentions push strongly toward Hard |
| 10 | `title_word_count` | −0.1386 | **+0.1185** | +0.0201 | +0.1587 | Strongest positive numeric separator specifically for Medium |

**Top Word TF-IDF Check:** Alongside genuine mathematical/algorithmic clues (`tfidf_desc__105` [+1.54 Hard], `tfidf_desc__000` [+1.59 Hard], `tfidf_desc__a_` [+2.26 Hard], `tfidf_title__ii` [+1.39 Medium], `tfidf_title__ex` [+1.69 Hard]), top text weights also capture platform phrasing (`kata` → Easy, `nums` / `return the` → Medium, `input the` → Hard). This is an expected property of stratified random splits across multiple competitive programming sources and should be kept in mind when evaluating Step 3 dense embeddings.

---

## 4. Plain-English Summary & Recommendation

### 1. How much did splitting `title`/`description` and setting `stop_words=None` improve Macro F1?
**On its own, it did not improve overall Macro F1** (`0.6396 → 0.6387` [−0.0009] for Logistic Regression; `0.6366 → 0.6343` [−0.0023] for LinearSVC), and it widened the Train–Val overfitting gap (`0.1428 → 0.2123` for LR) because expanding the word vocabulary from 10k to 23k with common function-word n-grams added memorization capacity. Its lone bright spot was nudging LR **Medium F1** up by **+0.0072** (`0.5122 → 0.5194`). The real gains came once we added the engineered numeric/`sample_io` features and raw character n-grams.

### 2. Which engineered numeric / `sample_io` features had the strongest signal?
Adding the 21 domain features lifted Validation Macro F1 by **+0.0053** over Setup 2 for LR (`0.6387 → 0.6440`, cutting CV std to an ultra-tight `±0.0038`) and **+0.0084** for LinearSVC (`0.6343 → 0.6427`), while shrinking the overfitting gap by ~0.010 on both models. The strongest individual numeric signals were:
- **Statement length & math density:** `desc_char_count` (`Hard=+0.88`, `Easy=−0.88`) paired with `desc_word_count`
- **`sample_io` structure:** `avg_input_lines` (`Hard=+0.38`, `Easy=−0.37`) and `num_samples` (`Easy=+0.34`)
- **Modulo & exponentiation indicators:** `has_mod_998244353` (`Hard=+0.17`), `count_caret` (`Hard=+0.14`), `mod_word_count` (`Hard=+0.13`), and `has_mod_1e9_7` (`Hard=+0.09`)
- **Medium-specific cue:** `title_word_count` (`Medium=+0.12`)

### 3. Did Medium F1 and the Train–Val gap improve, and which exact Step 2 configuration should we carry forward into Step 3?
- **Medium F1 improved substantially:** With **Setup 4 (`Split TF-IDF + Numeric/sample_io + char_wb (3, 5)` on raw description)**, Logistic Regression (`C=0.50`) lifted **Val Macro F1 by +2.53 percentage points** (`0.6396 → 0.6649 ± 0.0075`), raised **Medium F1 by +3.27 points** (`0.5122 → 0.5449`), and pushed **Medium recall above 50% for the first time** (`0.4659 → 0.5059`, +4.00pp). LinearSVC (`C=0.10`) showed the exact same pattern (`0.6366 → 0.6602`, +2.36pp; Medium F1 `0.5014 → 0.5277`).
- **Train–Val gap trade-off:** Adding 23k+ unigram/bigram + 20k char features widened the Train–Val gap compared to the simpler 10k-feature Step 1 baseline (`0.1428 → 0.1829` for LR), **but** Setup 4 actually **shrank** the gap relative to Setup 2 (`0.2123 → 0.1829`) and Setup 3 (`0.2014 → 0.1829`) while adding +2.53pp of genuine validation generalization.
- **Exact configuration to carry into Step 3 (Dense Embeddings):**
  - **Primary Step 2 benchmark & strong lexical+numeric branch:** **Setup 4 — `LogisticRegression(C=0.50, class_weight="balanced")`** with `tfidf_title (1,2)` + `tfidf_desc (1,2, stop_words=None)` + `tfidf_char_wb (3,5) on raw description` + **all 21 `log1p + StandardScaler` numeric & `sample_io` features** (`Val Macro F1 = 0.6649 ± 0.0075`, ~35 s/fold — easily worth the speed cost for a +2.09pp gain over Setup 3!).
  - **For Step 3 hybrid fusion (Dense Embeddings + Tabular Features):** Carry forward the **21 scaled numeric & `sample_io` features** directly alongside dense text embeddings (and optionally stack/ensemble with the Setup 4 lexical+char model, since `char_wb (3, 5)` captures raw math/symbol structure that semantic embeddings alone often smooth over).
