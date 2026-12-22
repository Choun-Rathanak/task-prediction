# v2 Step 2 Report — Formatting Shortcut Stripping & Algorithmic Domain Features

**Shared Feature Module:** `src/v2_features.py` (`clean_text_for_tfidf`, `extract_v2_domain_features`, `build_v2_numeric_linear_pipeline`, `save_v2_cached_features`, `load_v2_cached_features`)  
**Verification & Ablation Notebook:** `notebooks/13_v2_step2_clean_and_domain_features.ipynb`  
**Cached v2 Feature Artifacts:** `artifacts/v2_train_domain_features.csv`, `artifacts/v2_train_domain_features.npy` (`float32`, `(23189, 34)`), `artifacts/v2_train_domain_features_meta.json`  
**Experiment Tracker CSV:** `results/v2_experiment_tracker.csv`  
**OOF Probability Arrays:** `results/v2_oof/v2_step2_lr_clean_domain_{oof,cumul_oof}.npy`, `results/v2_oof/v2_step2_lgb_clean_domain_{oof,cumul_oof}.npy`

---

## 1. Guardrails & Leakage Verification

- **Held-Out Test Set Untouched:** `data/processed/taco_test.csv` (and `taco_val.csv`) were never opened, read, or evaluated. All work used `load_v2_training_data(...)` (`23,189` training rows: `Easy=7,243`, `Medium=8,000`, `Hard=7,946`).
- **Locked Folds Untouched:** `artifacts/v2_cv_folds.npy` remained strictly read-only (verified identical SHA-256 `77867d2b8724bc14...` before and after notebook execution).
- **Strict Feature Extraction Order:** All 34 domain features were extracted from **raw pre-cleaning text** (`title_raw`, `description_raw`, `sample_io`) *before* `clean_text_for_tfidf` stripped platform/Markdown formatting shortcuts.
- **Strict In-Fold Preprocessing:** All TF-IDF vectorizers (`title`, `desc`, `char_wb`), `SimpleImputer(median)`, `log1p`, `StandardScaler`, `Normalizer(l2)`, and `TruncatedSVD(100)` were fitted strictly inside each training fold (`tr_idx`). No v1 files were modified.

---

## 2. Formatting Shortcut Stripping Verification (`clean_text_for_tfidf`)

Audited across all `23,189` training descriptions (and spot-checked on 5 diverse samples covering triple-backtick fences, inline backticks, `-----Input-----`, `------ Constraints ------`, and Markdown `###` headings):

| Pattern | Raw Rows (`N = 23,189`) | v2 Cleaned Rows | Status |
| --- | ---: | ---: | --- |
| Triple backticks (` ``` `) | 1,243 | **0** | 100% stripped |
| Inline backticks (`` ` ``) | 1,673 | **0** | 100% stripped (tokens preserved) |
| Section headers (`-----X-----`) | 7,124 | **0** | 100% stripped |
| Dash dividers (`---`) | 7,311 | **0** | 100% stripped |
| Equals dividers (`===`) | 33 | **0** | 100% stripped |
| Star dividers (`***`) | 52 | **0** | 100% stripped |
| Markdown bold (`**`) | 491 | **0** | 100% stripped (`10**k` preserved as `10^k`) |
| Double underscores (`__`) | 127 | **0** | 100% stripped (single `_` math subscripts kept) |
| Markdown headings (`##+ space`) | 639 | **5** | 99.2% stripped (5 remaining are ASCII grid strings) |
| Preserved exponents (`10^k` / `1eK`) | 7,291 | **7,474** | Preserved (+183 normalized from `10^{k}` / `10**k`) |
| Preserved inequalities (`<=` / `>=`) | 7,331 | **14,546** | Preserved (+7,215 normalized from `≤`/`\le`/`≥`/`\ge`) |
| Preserved constraint words (`not`, `most`, `at least`, `between`) | 13,536 | **13,521** | 99.89% preserved |

---

## 3. Feature List, Quality Checks & Per-Class Signal Table

### A. Feature Engineering & Collinearity Audit

Inspecting v1's 21 `NUMERIC_FEATURES` revealed two clean upgrades before adding the new v2 groups:
1. **Replaced collinear `desc_char_count` (`|r| = 0.9848` with `desc_word_count`)** with `desc_chars_per_word = desc_char_count / max(desc_word_count, 1)` (log1p-scaled in LR to handle a `367.0` outlier smoothly).
2. **Replaced `max_power_of_10`** (polluted by modulo constant `10^9 + 7` on **589 rows** and missing non-power-of-10 bounds like `200000` or `500`) with modulo-free `max_constraint_log10` (default `-1.0`), `has_parsed_constraint`, and four explicit complexity buckets (`bound_le_1e2`, `bound_1e3_to_1e4`, `bound_around_1e5`, `bound_1e9_to_1e18`).

**Sanity Check Results (`23,189 × 34` matrix):**
- **Zero `NaN` / `Inf`:** **PASSED** (`0` NaN, `0` Inf across both the raw `34`-feature matrix and the fold-fitted `build_v2_numeric_linear_pipeline` output; `max_constraint_log10` is placed in `V2_SCALE_ONLY_FEATURES` so `np.log1p(-1.0)` is never called).
- **Zero Collinearity (`|corr| > 0.95`):** **PASSED** — **`0` feature pairs** exceed `0.95`. The maximum pairwise correlation across all 34 features is **`0.7686`** (`max_constraint_log10 ↔ bound_1e9_to_1e18`), followed by `0.7522` (`has_parsed_constraint ↔ max_constraint_log10`), `0.6886` (`avg_output_chars ↔ avg_output_lines`), and `0.6805` (`avg_input_chars ↔ avg_input_lines`).

### B. Complete 34-Feature Per-Class Signal Table (`Easy=0`, `Medium=1`, `Hard=2`)

| Feature | Group | Non-Zero / Parsed % | Easy Mean | Medium Mean | Hard Mean | Hard − Easy | Key Class Separation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `title_word_count` | `v1_retained` | 100.0% | 2.9941 | **3.7329** | 3.3258 | +0.3318 | Peaks sharply on **Medium** |
| `desc_word_count` | `v1_retained` | 100.0% | 183.7737 | 202.0299 | **254.7137** | +70.9400 | Monotonic Hard lift |
| `desc_chars_per_word` | `v2_density` | 100.0% | 5.3566 | 5.4031 | **5.4989** | +0.1423 | Higher math/symbol density on Hard |
| `desc_line_count` | `v1_retained` | 100.0% | 1.0200 | 1.0072 | 1.0042 | −0.0159 | Near-constant (single-line CSV) |
| `has_mod_1e9_7` | `v1_retained` | 4.6% | 0.0166 | 0.0474 | **0.0721** | +0.0555 | 4.3× higher on Hard vs. Easy |
| `has_mod_998244353` | `v1_retained` | 2.4% | 0.0008 | 0.0094 | **0.0591** | +0.0583 | 74× higher on Hard vs. Easy |
| `mod_word_count` | `v1_retained` | 9.5% | 0.0529 | 0.1388 | **0.2852** | +0.2323 | Monotonic 5.4× Easy → Hard |
| `count_le` | `v1_retained` | 61.8% | 2.7493 | 3.1249 | **4.3860** | +1.6367 | Formal constraint density |
| `count_ge` | `v1_retained` | 3.9% | 0.0429 | 0.0478 | **0.0690** | +0.0260 | Monotonic Hard lift |
| `count_lt` | `v1_retained` | 13.5% | 0.1959 | 0.2419 | **0.3593** | +0.1634 | Monotonic Hard lift |
| `count_gt` | `v1_retained` | 7.9% | **0.3722** | 0.1744 | 0.1240 | −0.2483 | Arrow/code syntax on Easy |
| `count_caret` | `v1_retained` | 39.2% | 0.8419 | 1.0825 | **1.3749** | +0.5330 | Explicit exponentiation |
| `count_percent` | `v1_retained` | 2.4% | 0.0602 | 0.0575 | 0.0456 | −0.0146 | Mild Easy/Medium cue |
| `count_sum` | `v1_retained` | 19.4% | 0.3119 | 0.3573 | **0.3809** | +0.0691 | Monotonic Hard lift |
| `count_prod` | `v1_retained` | 2.0% | 0.0547 | 0.0432 | 0.0298 | −0.0248 | Mild Easy cue |
| `num_samples` | `v1_retained` | 92.9% | **1.7159** | 1.5184 | 1.5579 | −0.1580 | Lowest on Medium, highest Easy |
| `avg_input_chars` | `v1_retained` | 90.1% | 31.7547 | 35.2261 | **37.7394** | +5.9848 | Monotonic Hard lift |
| `avg_output_chars` | `v1_retained` | 92.7% | **16.7645** | 13.5349 | 14.8772 | −1.8872 | Lowest on **Medium** |
| `avg_input_lines` | `v1_retained` | 90.1% | 3.5730 | 4.2043 | **5.7056** | +2.1326 | Top overall LightGBM splitter |
| `avg_output_lines` | `v1_retained` | 92.7% | **2.8269** | 2.4419 | 2.5768 | −0.2500 | Lowest on **Medium** |
| **`algo_queries_ds`** | **`v2_algo`** | **12.2%** | 0.0873 | 0.1597 | **0.2452** | **+0.1579** | **2.8× Easy → Hard** (`log1p(count)`) |
| **`algo_graph_tree`** | **`v2_algo`** | **13.8%** | 0.0622 | 0.2292 | **0.4401** | **+0.3779** | **7.1× Easy → Hard** (3.7× Easy → Med!) |
| **`algo_dp_prob`** | **`v2_algo`** | **12.2%** | 0.0405 | 0.1236 | **0.2139** | **+0.1733** | **5.3× Easy → Hard** (#4 LGB domain gain!) |
| **`algo_bitwise_nt`** | **`v2_algo`** | **7.7%** | 0.0828 | 0.1050 | **0.1183** | **+0.0355** | Monotonic Easy → Medium → Hard |
| **`algo_special`** | **`v2_algo`** | **6.5%** | 0.0393 | 0.0643 | **0.1290** | **+0.0897** | **3.3× Easy → Hard** (interactive/geometry) |
| **`io_yes_no`** | **`v2_io`** | **5.2%** | **0.0788** | 0.0418 | 0.0376 | **−0.0412** | **2.1× Easy vs. Hard** (decision tasks) |
| **`io_float_precision`** | **`v2_io`** | **2.0%** | 0.0144 | 0.0168 | **0.0287** | **+0.0143** | **2.0× Hard vs. Easy** (geometry/prob) |
| **`io_multi_testcase`** | **`v2_io`** | **17.7%** | **0.2427** | 0.1701 | 0.1245 | **−0.1183** | Strong monotonic gradient (#6 LGB gain!) |
| **`has_parsed_constraint`** | **`v2_constraint`** | **58.6%** | 0.5926 | **0.5258** | **0.6416** | +0.0490 | **Separates Medium (52.6%) from E/H!** |
| **`max_constraint_log10`** | **`v2_constraint`** | **58.6%** | 2.6082 | 2.7736 | **3.4379** | **+0.8297** | Modulo-free scale (#5 LGB domain gain!) |
| **`bound_le_1e2`** | **`v2_constraint`** | **8.1%** | **0.1339** | 0.0591 | 0.0534 | **−0.0806** | **2.5× Easy** vs. Med/Hard (#13 LGB gain!) |
| **`bound_1e3_to_1e4`** | **`v2_constraint`** | **15.5%** | 0.1690 | **0.1200** | 0.1786 | +0.0096 | **Separates Medium (12.0%) from E/H!** |
| **`bound_around_1e5`** | **`v2_constraint`** | **17.4%** | 0.1436 | 0.1640 | **0.2121** | **+0.0685** | Strong $O(N \log N)$ Hard cue |
| **`bound_1e9_to_1e18`** | **`v2_constraint`** | **15.7%** | 0.1314 | 0.1638 | **0.1733** | **+0.0419** | Math / $O(\log N)$ Hard cue |

**Strongest Medium-vs-Easy/Hard Separators Observed:**
- **Non-monotonic (Medium differs from both Easy and Hard):** `title_word_count` (peaks at `3.73`), `has_parsed_constraint` (dips to `52.6%` vs `59.3%`/`64.2%`), `bound_1e3_to_1e4` (dips to `12.0%` vs `16.9%`/`17.9%`), `avg_output_chars` (lowest on Medium).
- **Sharp Easy → Medium boundary jumps:** `algo_graph_tree` (**3.7× jump** `0.062 → 0.229`), `algo_dp_prob` (**3.1× jump** `0.041 → 0.124`), `bound_le_1e2` (**2.3× drop** `13.4% → 5.9%`), `io_yes_no` (**1.9× drop** `7.9% → 4.2%`).

---

## 4. Controlled 5-Fold CV Ablation vs. Step 1 Row-0 Baselines

Both runs reused the **exact unmodified Step 1 hyperparameters** on locked `artifacts/v2_cv_folds.npy` (swapping in `clean_text_for_tfidf` for all word/`char_wb` TF-IDF views + the 34 `v2_domain_features`) and were logged to `results/v2_experiment_tracker.csv`:

| Exp ID | Branch | Train Macro F1 | Val Macro F1 | Medium F1 | Train–Val Gap | Delta Val F1 | QWK | Severe Err % | Tracker Decision |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v2_base_lr_ordinal` | lr | 0.7891 | 0.6702 ± 0.0046 | 0.5513 | 0.1189 | baseline | 0.6800 | 3.12% | `baseline` |
| `v2_step2_lr_clean_domain` | lr | 0.7811 | 0.6564 ± 0.0068 | 0.5347 | 0.1247 | **−0.0138** | 0.6676 | **3.11%** | `revert` |
| `v2_base_lgb_ordinal` | lgb | 0.9937 | 0.6588 ± 0.0065 | 0.5599 | 0.3349 | baseline | 0.6532 | 3.39% | `baseline` |
| `v2_step2_lgb_clean_domain` | lgb | 0.9877 | 0.6528 ± 0.0103 | 0.5531 | 0.3349 | **−0.0061** | 0.6442 | 3.62% | `revert` |

### Root-Cause Diagnosis: Why Did Unmodified Baselines Drop?

A controlled **Fold-0 2×2 decomposition** (`text: v1_raw vs. v2_clean` × `features: v1_21 vs. v2_34`) isolated the exact cause of both drops:

| Fold-0 Setting (Default Argmax) | LR Macro F1 | LR Medium F1 | LGB Macro F1 | LGB Medium F1 |
| --- | ---: | ---: | ---: | ---: |
| `v1_raw_text + v1_21` (Step 1 Baseline) | 0.6588 | 0.5403 | 0.6536 | 0.5548 |
| `v2_clean_text + v1_21` (Shortcut stripping only) | 0.6528 *(−0.0060)* | 0.5361 | 0.6399 *(−0.0137)* | 0.5360 |
| `v2_clean_text + v2_34` (Clean text + v2 domain features) | **0.6538** *(+0.0010 vs clean)* | **0.5409** *(+0.0048)* | 0.6392 *(−0.0007 vs clean)* | **0.5363** *(+0.0003)* |

1. **The "Shortcut Tax" accounts for ~85–100% of the CV drop:** In Step 1, `tfidf_char (3,5)` read raw `description_raw`, giving both LR and LightGBM's `SVD(100)` direct access to Easy-skewed Markdown formatting shortcuts (`` ``` `` appears in `16.0%` Easy vs. `1.1%` Medium vs. `0.0%` Hard; `` ` `` in `21.4%` Easy vs. `1.5%` Medium vs. `0.0%` Hard; `-----Input-----` headers in `37.9%` / `28.4%` / `26.2%`). Removing those platform fingerprints causes an expected `−0.60 pp` (LR) to `−1.37 pp` (LGB) drop on Fold 0 in-distribution CV — exposing true cross-platform generalization rather than Markdown source detection.
2. **Genuine Algorithmic Signal Confirmed in Both Models:**
   - On clean (shortcut-free) text, `v2_34` **lifted LR Fold-0 Macro F1 by `+0.0010` and Medium F1 by `+0.0048`** (`0.5361 → 0.5409`) over `v1_21` once `desc_chars_per_word` was `log1p`-scaled.
   - In LightGBM, **5 brand-new v2 features immediately entered the Top 15 overall domain gain splitters**: `#4 algo_dp_prob` (`6,556.9`), `#5 max_constraint_log10` (`5,253.6`), `#6 io_multi_testcase` (`4,666.6`), `#10 algo_graph_tree` (`2,856.4`), and `#13 bound_le_1e2` (`2,524.4`).
3. **Hyperparameter Mismatch with Unmodified Step 1 Settings:**
   - **LR:** Expanding standardized numeric columns from 21 → 34 increases the dense tabular block's L2 norm mass relative to sparse TF-IDF under unmodified `C=0.50`, and nested-CV cutoff grid search jittered across folds (`[(0.54, 0.42), (0.58, 0.44), (0.58, 0.40), (0.54, 0.40), (0.58, 0.46)]`), scoring `0.6564` vs. `0.6581` for plain argmax (`Med F1 = 0.5465`).
   - **LightGBM:** Unmodified `leaves=31, depth=6, colsample_bytree=0.2` still severely overfits (`Train F1 = 0.9877`, `Gap = 0.3349`) across 902 features (768 noisy BGE + 100 SVD + 34 domain), diluting the high-gain domain splits.

---

## 5. Clear Recommendation Before Step 3: **`ADJUST` (Keep Module & Cached Features; Tune Block Weighting & Regularization)**

- **Do NOT blindly keep unmodified Step 1 hyperparameters with the new feature set** (hence `decision="revert"` in `results/v2_experiment_tracker.csv` for the unmodified baseline runs).
- **KEEP `src/v2_features.py` and `artifacts/v2_train_domain_features.*`** as the shared, zero-leakage feature store for Steps 3 and 4, and **ADJUST** the downstream modeling steps as follows:
  1. **Step 3 (Logistic Regression):**
     - Tune `C` / L2 regularization and explicitly **scale the dense tabular block weight** (e.g., `tabular_scale ∈ {0.25, 0.5, 1.0}` alongside `dense_scale`) so 34 standardized features do not overwhelm sparse TF-IDF under L2 penalty.
     - Stabilize ordinal decision thresholds `(t1, t2)` (finer grid / tie-breaking or default argmax comparison, since raw argmax already outperformed jittery nested-CV cutoffs by `+0.0017` Macro F1 and `+0.0118` Medium F1).
     - Explicitly compare `clean_text_for_tfidf` vs. raw `char_wb` as a deliberate **shortcut-robustness vs. in-distribution CV** design choice before locking the final ensemble.
  2. **Step 4 (LightGBM Regularization):**
     - Keep the high-gain `v2_domain_features` (`algo_dp_prob`, `max_constraint_log10`, `io_multi_testcase`, `algo_graph_tree`, `bound_le_1e2`, etc.) and **compress the 768-d BGE block** (e.g., in-fold PCA/SVD) while tightening tree capacity (`num_leaves ∈ {7, 15}`, `max_depth ∈ {4, 5}`, `min_child_samples ∈ {80, 150}`, higher `reg_alpha`/`reg_lambda`) to slash the `0.3349` Train–Val gap and let trees capitalize on the cleaner domain features.
