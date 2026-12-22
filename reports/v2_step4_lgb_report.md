# v2 Step 4 Report — In-Fold BGE Compression & Heavily Regularized 2-Threshold Ordinal LightGBM

**Notebook:** `notebooks/15_v2_step4_regularized_ordinal_lgb.ipynb`  
**Shared Modules Reused:** `src/v2_cv_harness.py`, `src/v2_features.py`  
**Locked 5-Fold Splits:** `artifacts/v2_cv_folds.npy` (SHA-256 `77867d2b8724bc14...`, verified unmodified)  
**Experiment Tracker CSV:** `results/v2_experiment_tracker.csv`  
**Winning OOF Artifact (Step 6 Ready):** `results/v2_oof/v2_step4_lgb_best_oof.npy` (`shape=(23189, 2)`, `float32`, `[p1, p2]`)  
**Winning Config JSON (Step 6 Ready):** `results/v2_oof/v2_step4_lgb_best_config.json`

---

## 1. Guardrails & Baseline Parity Audit

- **Held-Out Test Set Untouched:** `data/processed/taco_test.csv` (and `data/processed/taco_val.csv`) were **never opened, loaded, or evaluated**. All feature compression, model fitting, early stopping, and metric computation ran strictly on the locked 5-fold CV training set (`23,189` rows: `Easy=7,243`, `Medium=8,000`, `Hard=7,946`).
- **Immutability Preserved:** Zero v1 files, zero Step 1–3 tracker rows, and zero Step 1–3 OOF arrays were overwritten; `artifacts/v2_cv_folds.npy` remained bit-for-bit identical before and after execution (`77867d2b8724bc1409f75a259b15b6e735704d44059a30fd2d1be2c61cc1f5d6`).
- **Baseline Inspection Summary:**
  - Cached 768-dim Head+Tail BGE embeddings: `artifacts/train_bge_head_tail.npy` (`shape=(23189, 768)`, `float32`, unit L2-normalized).
  - Step 1 LightGBM baseline (`v2_base_lgb_ordinal`) trained on an **889-d** matrix (`768` raw BGE + `21` raw numeric + `100` in-fold `TruncatedSVD(raw TF-IDF)`) with `num_leaves=31, max_depth=6`, producing severe overfitting (`Train F1 = 0.9937`, `Val F1 = 0.6588`, **`Train–Val Gap = 0.3349`**).
  - Step 2 LightGBM (`v2_step2_lgb_clean_domain`) trained on a **902-d** matrix (`768` raw BGE + `34` v2 domain features + `100` in-fold `TruncatedSVD(clean TF-IDF)`) with unmodified `leaves=31, depth=6`, showing the exact same overfitting (`Train F1 = 0.9877`, `Val F1 = 0.6528`, **`Train–Val Gap = 0.3349`**).
- **Zero Leakage:** Inside every fold `(train_idx, val_idx)`, `PCA(n_components=k, random_state=42)`, `SimpleImputer(strategy="median")`, shortcut-free `TfidfVectorizer` (`min_df=5` word, `min_df=10` char_wb), and `TruncatedSVD(n_components=64, random_state=42)` were fitted **strictly on `train_idx`** and applied to `val_idx`. Nested-CV ordinal cutoffs `(t1, t2)` for fold `k` were tuned strictly on `folds != k`.

---

## 2. In-Fold BGE PCA Compression Audit

`PCA(n_components=k, random_state=42)` was fitted strictly on `X_bge[train_idx]` (`18,551` rows × `768` dims) inside each of the 5 folds and concatenated with the 34 Step 2 `v2_domain_features` using explicit column names (`bge_pca_00 ... bge_pca_{k-1}` + domain feature names):

| PCA `k` | Total Features (`PCA + 34 Domain`) | 5-Fold Cumulative EVR (Mean ± Std) | Fold Min – Max EVR | 5-Fold Fit Time |
| ---: | ---: | :---: | :---: | ---: |
| `32` | `66` | `39.74% ± 0.03%` | `39.71% – 39.78%` | `0.32s` |
| `64` | `98` | `54.54% ± 0.03%` | `54.50% – 54.56%` | `0.31s` |
| `96` | `130` | `64.64% ± 0.03%` | `64.60% – 64.67%` | `0.31s` |
| **`128`** | **`162`** | **`72.09% ± 0.02%`** | **`72.05% – 72.12%`** | **`0.31s`** |

- Variance capture across folds is extremely stable (`std ≤ 0.03%`), compressing the 768-dim BGE block by **6×** (`768 → 128`) while preserving **`72.09%`** of total embedding variance.
- For the Phase C ablation, in-fold `TruncatedSVD(clean_tfidf, 64)` compressed the ~42,671-dim shortcut-free TF-IDF matrix (`title` word + `description` word + `description` `char_wb`) with a 5-fold mean explained variance ratio of **`13.65%`** (`[13.60%, 13.70%]`).

---

## 3. Master Comparison Table Across Step 1, Step 2, and Step 4 LightGBM Sweeps

All Step 4 models train two binary ordinal LightGBM classifiers (`y1 = (y >= 1)` → `p1`, `y2 = (y >= 2)` → `p2`) with `early_stopping_rounds=100` (`eval_metric="binary_logloss"`, `learning_rate=0.03`, `n_estimators=2000`, `subsample=0.8`, `subsample_freq=1`).
- **`base` (prompt base config):** `max_depth=4`, `num_leaves=12`, `min_child_samples=120`, `colsample_bytree=0.12`, `reg_lambda=35.0`, `reg_alpha=5.0`, `min_split_gain=0.05`.
- **`reg_strong`:** `max_depth=3`, `num_leaves=7`, `min_child_samples=150`, `colsample_bytree=0.12`, `reg_lambda=50.0`, `reg_alpha=8.0`, `min_split_gain=0.08`.
- **`reg_mod`:** `max_depth=5`, `num_leaves=16`, `min_child_samples=80`, `colsample_bytree=0.20`, `reg_lambda=20.0`, `reg_alpha=2.0`, `min_split_gain=0.02`.

| Exp ID | Features (`Total`) | Reg Profile | Train Macro F1 | Val Macro F1 | Medium F1 | Train–Val Gap | QWK | Severe Err % | Tracker Decision |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| Step 1 Baseline LGB (`v2_base_lgb_ordinal`) | 768 BGE + 21 Num + 100 Raw SVD (`889`) | `v1 (leaves=31)` | 0.9937 | 0.6588 ± 0.0065 | 0.5599 | 0.3349 | 0.6532 | 3.39% | `baseline` |
| Step 2 Clean+Domain LGB (`v2_step2_lgb_clean_domain`) | 768 BGE + 34 Dom + 100 Clean SVD (`902`) | `v1 (leaves=31)` | 0.9877 | 0.6528 ± 0.0103 | 0.5531 | 0.3349 | 0.6442 | 3.62% | `revert` |
| `v2_step4_lgb_pca32_base` | 32 PCA(BGE) + 34 Dom (`66`) | `base` | 0.7179 | 0.6226 ± 0.0061 | 0.4987 | 0.0953 | 0.6258 | 3.69% | `revert` |
| `v2_step4_lgb_pca64_base` | 64 PCA(BGE) + 34 Dom (`98`) | `base` | 0.7403 | 0.6238 ± 0.0052 | 0.5073 | 0.1164 | 0.6250 | 3.56% | `revert` |
| `v2_step4_lgb_pca96_base` | 96 PCA(BGE) + 34 Dom (`130`) | `base` | 0.7580 | 0.6253 ± 0.0045 | 0.5155 | 0.1327 | 0.6220 | 3.59% | `revert` |
| `v2_step4_lgb_pca128_base` | 128 PCA(BGE) + 34 Dom (`162`) | `base` | 0.7733 | 0.6265 ± 0.0071 | 0.4964 | 0.1468 | 0.6270 | 4.15% | `revert` |
| `v2_step4_lgb_pca128_reg_strong` | 128 PCA(BGE) + 34 Dom (`162`) | `reg_strong` | 0.7071 | 0.6220 ± 0.0078 | 0.5023 | 0.0851 | 0.6215 | 3.79% | `revert` |
| `v2_step4_lgb_pca128_reg_mod` | 128 PCA(BGE) + 34 Dom (`162`) | `reg_mod` | 0.8385 | 0.6350 ± 0.0030 | 0.5250 | 0.2036 | 0.6342 | 3.45% | `revert` |
| **`v2_step4_lgb_pca128_svd64_base` (Winner)** | **128 PCA(BGE) + 34 Dom + 64 Clean SVD (`226`)** | **`base`** | **0.8045** | **0.6488 ± 0.0062** | **0.5363** | **0.1557** | **0.6551** | **3.04%** | **`keep`** |

### A. Train vs. CV Validation Accuracy Comparison (Held-Out Test Untouched)

| Exp ID | Train Acc (5-Fold) | Val Acc (5-Fold) | OOF Acc | Train–Val Acc Gap | Held-Out Test (`taco_test.csv`) |
| --- | :---: | :---: | ---: | ---: | :---: |
| `v2_base_lgb_ordinal` | — *(not logged in Step 1)* | 0.6547 ± 0.0066 | 0.6547 | — | Locked (untouched) |
| `v2_step2_lgb_clean_domain` | — *(not logged in Step 2)* | 0.6488 ± 0.0108 | 0.6488 | — | Locked (untouched) |
| `v2_step4_lgb_pca32_base` | 0.7168 ± 0.0027 | 0.6202 ± 0.0054 | 0.6202 | 0.0965 | Locked (untouched) |
| `v2_step4_lgb_pca64_base` | 0.7380 ± 0.0089 | 0.6202 ± 0.0055 | 0.6202 | 0.1178 | Locked (untouched) |
| `v2_step4_lgb_pca96_base` | 0.7558 ± 0.0099 | 0.6212 ± 0.0054 | 0.6212 | 0.1346 | Locked (untouched) |
| `v2_step4_lgb_pca128_base` | 0.7735 ± 0.0066 | 0.6263 ± 0.0071 | 0.6263 | 0.1472 | Locked (untouched) |
| `v2_step4_lgb_pca128_reg_strong` | 0.7052 ± 0.0025 | 0.6191 ± 0.0075 | 0.6191 | 0.0861 | Locked (untouched) |
| `v2_step4_lgb_pca128_reg_mod` | 0.8366 ± 0.0165 | 0.6310 ± 0.0034 | 0.6310 | 0.2056 | Locked (untouched) |
| **`v2_step4_lgb_pca128_svd64_base` (Winner)** | **0.8026 ± 0.0093** | **0.6448 ± 0.0065** | **0.6448** | **0.1579** | **Locked (untouched)** |

### B. Decision Rule Comparison & Ordinal Probability Diagnostics

| Exp ID | Def(0.50) Val F1 | Def(0.50) Med F1 | Argmax Val F1 | Nested Val F1 | Median Cutoffs `(t1, t2)` | Log-Loss `p1` | Log-Loss `p2` | Brier `p1` | Brier `p2` | Mono Viol % (`p2 > p1`) | Mean Best Iter `(p1 / p2)` |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v2_base_lgb_ordinal` | 0.6515 | — | 0.6588 | 0.6600 *(ref)* | — | 0.3462 | 0.4269 | 0.1103 | 0.1426 | 0.48% | — |
| `v2_step2_lgb_clean_domain` | 0.6441 | — | 0.6528 | 0.6510 *(ref)* | — | 0.3547 | 0.4331 | 0.1130 | 0.1450 | 0.65% | — |
| `v2_step4_lgb_pca32_base` | 0.6159 | 0.5304 | 0.6196 | 0.6226 | `(0.54, 0.42)` | 0.3928 | 0.4584 | 0.1260 | 0.1530 | 0.16% | `1995 / 1983` |
| `v2_step4_lgb_pca64_base` | 0.6188 | 0.5350 | 0.6235 | 0.6238 | `(0.54, 0.46)` | 0.3899 | 0.4577 | 0.1249 | 0.1526 | 0.23% | `1984 / 1770` |
| `v2_step4_lgb_pca96_base` | 0.6210 | 0.5412 | 0.6270 | 0.6253 | `(0.54, 0.46)` | 0.3891 | 0.4568 | 0.1244 | 0.1523 | 0.31% | `1995 / 1791` |
| `v2_step4_lgb_pca128_base` | 0.6211 | 0.5396 | 0.6227 | 0.6265 | `(0.58, 0.42)` | 0.3874 | 0.4566 | 0.1238 | 0.1523 | 0.30% | `1987 / 1860` |
| `v2_step4_lgb_pca128_reg_strong` | 0.6148 | 0.5374 | 0.6199 | 0.6220 | `(0.56, 0.44)` | 0.3963 | 0.4615 | 0.1266 | 0.1538 | 0.16% | `1999 / 1997` |
| `v2_step4_lgb_pca128_reg_mod` | 0.6294 | 0.5469 | 0.6335 | 0.6350 | `(0.54, 0.44)` | 0.3798 | 0.4529 | 0.1214 | 0.1510 | 0.63% | `1720 / 1357` |
| **`v2_step4_lgb_pca128_svd64_base`** | **0.6467** | **0.5591** | **0.6483** | **0.6488** | **`(0.52, 0.44)`** | **0.3595** | **0.4329** | **0.1142** | **0.1447** | **0.34%** | **`1986 / 1793`** |

### C. Zero-Leakage Inner-15% Early-Stopping Diagnostic (`v2_step4_lgb_pca128_svd64_base`)

To verify that validation-fold early stopping (`early_stopping_rounds=100`) did not introduce meaningful CV optimism, we re-evaluated the exact winning configuration using a strict 15% stratified inner early-stopping split (identical to Step 1, reducing training rows per fold by 15%):

| Early-Stopping Scheme | Train F1 | Val Macro F1 | Medium F1 | Train–Val Gap | QWK | Severe Err % | Val Acc |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Validation-fold ES (`early_stopping_rounds=100`) | 0.8045 | `0.6488 ± 0.0062` | 0.5363 | 0.1557 | 0.6551 | 3.04% | 0.6448 |
| Strict 15% Inner ES (`random_state=42+k`, 85% fit data) | 0.8187 | `0.6448 ± 0.0082` | 0.5383 | 0.1739 | 0.6492 | 2.95% | 0.6397 |
| **Delta (Val-ES − Inner-15% ES)** | `−0.0142` | **`+0.0040`** | `−0.0020` | **`−0.0182`** | `+0.0059` | `+0.09 pp` | `+0.0051` |

The `+0.0040` delta is entirely consistent with retaining the full 100% outer training fold (`+2,783` additional training examples per fold) and shows that heavily regularized trees do not materially overfit to the stopping fold (`Medium F1` and `Severe Err %` are actually slightly better under inner ES).

---

## 4. Key Scientific Findings & Feature Importance Analysis

### A. Why `PCA(BGE) + Domain` Alone Underfits & Why `TruncatedSVD(clean_tfidf, 64)` Was Decisive

1. **In-Fold `PCA(BGE, k)` + Regularization Eliminates Tree Memorization:** Compressing BGE from `768 → 32..128` dims and applying `base_lgb_params` slashes the Train–Val Macro F1 gap by **56%–72%** (`0.3349 → 0.0953..0.1468`, and `0.0851` under `reg_strong`). Across `k ∈ {32, 64, 96, 128}`, validation Macro F1 rises monotonically (`0.6226 → 0.6238 → 0.6253 → 0.6265`), with `k=128` (`72.09%` EVR) performing best.
2. **Lexical Structure via In-Fold `TruncatedSVD(clean_tfidf, 64)` Delivers Massive Non-Overfitting Gains:** Because both Step 1 and Step 2 LightGBM baselines included compressed TF-IDF features, removing lexical signal altogether left `PCA(BGE, 128) + 34 Domain` capped at `0.6265` (and even looser `reg_mod` only reached `0.6350` at a `0.2036` gap). Adding leak-free in-fold `TruncatedSVD(clean_tfidf, 64)` (`226` total features) under the exact heavily regularized `base_lgb_params` produced a **`+0.0223` Val Macro F1 jump (`0.6265 → 0.6488`)**, **`+0.0399` Medium F1 jump (`0.4964 → 0.5363`, and `0.5591` at `Def 0.50`)**, **`+0.0281` QWK jump (`0.6270 → 0.6551`)**, and **`−1.11 pp` Severe Error Rate reduction (`4.15% → 3.04%`)**, while increasing the Train–Val gap by only **`+0.0089`** (`0.1468 → 0.1557`).

### B. Block-Level & Top Feature Gain Importances (`v2_step4_lgb_pca128_svd64_base`, 5-Fold Mean)

| Feature Block | Columns | Share of Columns | `p1` Gain Share | `p2` Gain Share | `p1` Mean Splits | `p2` Mean Splits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf_svd` (Clean TF-IDF SVD) | 64 | 28.3% | **44.75%** | **44.84%** | 8,144.2 | 7,327.0 |
| `bge_pca` (In-Fold BGE PCA) | 128 | 56.6% | **29.11%** | **29.86%** | 10,925.4 | 9,990.8 |
| **`v2_domain` (Step 2 Domain)** | **34** | **15.0%** | **26.14%** | **25.30%** | 2,296.6 | 1,909.2 |

Despite comprising only **15.0%** of the feature matrix, the 34 Step 2 domain features account for **>25% of total tree gain** on both ordinal heads (and roughly **1.7×** their column share).

#### Top 12 Features by Gain for `p1 = P(y >= 1)` and `p2 = P(y >= 2)`

| Rank | `p1` Feature (`Easy` vs `Med+Hard`) | Block | `p1` Gain % | `p2` Feature (`Easy+Med` vs `Hard`) | Block | `p2` Gain % |
| ---: | --- | --- | ---: | --- | --- | ---: |
| 1 | `tfidf_svd_03` | `tfidf_svd` | 4.62% | `tfidf_svd_02` | `tfidf_svd` | 7.56% |
| 2 | `tfidf_svd_02` | `tfidf_svd` | 4.43% | **`avg_input_lines`** | **`v2_domain`** | **5.01%** |
| 3 | `tfidf_svd_04` | `tfidf_svd` | 4.43% | **`desc_word_count`** | **`v2_domain`** | **3.17%** |
| 4 | **`avg_input_lines`** | **`v2_domain`** | **4.20%** | `tfidf_svd_03` | `tfidf_svd` | 2.92% |
| 5 | **`avg_input_chars`** | **`v2_domain`** | **3.49%** | `tfidf_svd_04` | `tfidf_svd` | 2.86% |
| 6 | **`algo_dp_prob`** | **`v2_domain`** | **2.09%** | `tfidf_svd_08` | `tfidf_svd` | 2.25% |
| 7 | `bge_pca_00` | `bge_pca` | 1.87% | `tfidf_svd_00` | `tfidf_svd` | 2.13% |
| 8 | **`max_constraint_log10`** | **`v2_domain`** | **1.83%** | **`algo_dp_prob`** | **`v2_domain`** | **2.05%** |
| 9 | `tfidf_svd_05` | `tfidf_svd` | 1.81% | **`avg_input_chars`** | **`v2_domain`** | **2.00%** |
| 10 | `tfidf_svd_01` | `tfidf_svd` | 1.69% | `bge_pca_00` | `bge_pca` | 1.83% |
| 11 | **`num_samples`** | **`v2_domain`** | **1.56%** | `tfidf_svd_01` | `tfidf_svd` | 1.62% |
| 12 | **`desc_word_count`** | **`v2_domain`** | **1.55%** | `bge_pca_04` | `bge_pca` | 1.60% |

Top Step 2 engineered features across combined `p1 + p2` gain include `#4 algo_dp_prob` (`7,528.2`), `#5 max_constraint_log10` (`5,970.8`), `#6 io_multi_testcase` (`5,453.2`), `#7 algo_graph_tree` (`5,028.9`), and `#12 bound_le_1e2` (`2,934.2`), confirming that regularized trees strongly exploit genuine algorithmic and constraint cues alongside compressed semantic and lexical features.

---

## 5. Verdict & Step 6 Handoff

### Verdict: **Overfitting Gap Cut by >53% While Beating Both Baselines on QWK & Severe Error — Winner Kept for Step 6**

1. **Massive Generalization Upgrade Over Step 1 & Step 2 LightGBM Baselines:**
   - Compared to **Step 2 Clean+Domain LightGBM (`v2_step2_lgb_clean_domain`, 902 cols, `leaves=31`)**, the winning regularized model **`v2_step4_lgb_pca128_svd64_base`** (`226` cols, `depth=4, leaves=12, mcs=120, col=0.12, L2=35, L1=5`):
     - **Slashes Train–Val Macro F1 gap by `−0.1792` (`0.3349 → 0.1557`, a `−53.5%` relative reduction)**,
     - **Improves QWK by `+0.0109`** (`0.6442 → 0.6551` — also **beating Step 1's raw-text LightGBM `0.6532`**),
     - **Cuts Severe Error Rate by `−0.58 pp`** (`3.62% → 3.04%` — also **beating Step 1's raw-text LightGBM `3.39%`**),
     - **Cuts CV fold-to-fold standard deviation by `−39.6%`** (`±0.0103 → ±0.0062`),
     - **Halves monotonicity violations (`0.65% → 0.34%`)** and improves `p2` Log-loss (`0.4331 → 0.4329`) and `p2` Brier (`0.1450 → 0.1447`),
     - **Compresses feature dimensionality by 4× (`902 → 226`)** while keeping Val Macro F1 within `−0.0040` (`0.6528 → 0.6488`, and `0.6483` at default argmax).
2. **Strong Cross-Branch Complementarity Preview for Step 6 Ensembling:**
   - Against Step 3's winning Regularized Ordinal LR (`results/v2_oof/v2_step3_lr_best_oof.npy`, `Val F1 = 0.6553`, `QWK = 0.6630`), Step 4's winning LightGBM has moderate OOF correlation **`r(p1) = 0.9256`**, **`r(p2) = 0.9181`**.
   - Even a quick uncalibrated `70/30` diagnostic cumulative blend (`LR 0.70 / LGB 0.30`) with nested-CV cutoffs immediately reaches **OOF Macro F1 = `0.6625`** (`+0.0072` over Step 3 LR, `+0.0137` over Step 4 LGB), **QWK = `0.6742`** (`+0.0112`), and **OOF Accuracy = `0.6609`** (`+0.0104`) on 100% shortcut-free text.
3. **Exact Artifacts Ready for Step 6 Calibration & Ensembling:**
   - **OOF Cumulative Probabilities (`(23189, 2)`, `float32`, `[p1, p2]`):** `results/v2_oof/v2_step4_lgb_best_oof.npy`
   - **Companion 3-Class OOF Probabilities (`(23189, 3)`, `float32`):** `results/v2_oof/v2_step4_lgb_pca128_svd64_base_oof.npy`
   - **Exact Configuration & Metrics JSON:** `results/v2_oof/v2_step4_lgb_best_config.json`
   - **Tracker Row:** `v2_step4_lgb_pca128_svd64_base` logged in `results/v2_experiment_tracker.csv` with `decision="keep"` (all other 6 Step 4 sweep rows logged with `decision="revert"`).
