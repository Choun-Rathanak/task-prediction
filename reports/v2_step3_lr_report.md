# v2 Step 3 Report — Regularized 2-Threshold Ordinal TF-IDF + Logistic Regression

**Notebook:** `notebooks/14_v2_step3_regularized_ordinal_lr.ipynb`  
**Shared Modules Reused:** `src/v2_cv_harness.py`, `src/v2_features.py`  
**Locked 5-Fold Splits:** `artifacts/v2_cv_folds.npy` (SHA-256 `77867d2b8724bc14...`, verified unmodified)  
**Experiment Tracker CSV:** `results/v2_experiment_tracker.csv`  
**Winning OOF Artifact (Step 6 Ready):** `results/v2_oof/v2_step3_lr_best_oof.npy` (`shape=(23189, 2)`, `float32`, `[p1, p2]`)  
**Winning Config JSON (Step 6 Ready):** `results/v2_oof/v2_step3_lr_best_config.json`

---

## 1. Guardrails & Input Parity Audit

- **Held-Out Test Set Untouched:** `data/processed/taco_test.csv` (and `data/processed/taco_val.csv`) were **never opened, loaded, or evaluated**. All training, threshold selection, and accuracy/F1 evaluation ran strictly on the locked 5-fold CV training set (`23,189` rows: `Easy=7,243`, `Medium=8,000`, `Hard=7,946`).
- **Immutability Preserved:** Zero v1 files, zero Step 1/Step 2 logs, and zero Step 1/Step 2 OOF files were overwritten; `artifacts/v2_cv_folds.npy` remained bit-for-bit identical before and after execution.
- **Step 1 Baseline Parity Audit:** Inspecting `notebooks/12_v2_step1_lock_cv_harness.ipynb` and `notebooks/13_v2_step2_clean_and_domain_features.ipynb` confirmed that `v2_base_lr_ordinal` and `v2_step2_lr_clean_domain` both combined:
  1. Separate `title` word TF-IDF (`max_features=3000`, `ngram_range=(1,2)`, `stop_words=None`),
  2. `description` word TF-IDF (`max_features=20000`, `ngram_range=(1,2)`, `stop_words=None`),
  3. `char_wb` TF-IDF (`max_features=20000`, `ngram_range=(3,5)`),
  4. Scaled domain features (`21` in Step 1, `34` v2 domain features via `build_v2_numeric_linear_pipeline` in Step 2), and
  5. Cached Head+Tail BGE embeddings (`0.5 * L2(BGE 768)` from `artifacts/train_bge_head_tail.npy`).
  
  Therefore, Step 3 executed the tightened TF-IDF (`min_df=5` word, `min_df=10` char) + 34 v2 domain feature sweep across `C ∈ {0.15, 0.20, 0.25, 0.30}` **both without BGE and with BGE** (8 total 5-fold CV runs) for strict apples-to-apples comparison.
- **Zero Leakage:** All `TfidfVectorizer` instances, `build_v2_numeric_linear_pipeline` (`SimpleImputer -> log1p` on count columns `-> StandardScaler`), and `Normalizer(l2)` were fitted strictly on `train_idx` inside every fold. Nested-CV cutoffs `(t1, t2)` for fold `k` were tuned strictly on `folds != k`.

---

## 2. Master Comparison Table Across Step 1, Step 2, and Step 3 `C` Sweeps

All models below use 2-threshold ordinal L2 Logistic Regression (`p1 = P(y >= 1)`, `p2 = P(y >= 2)`, `solver="lbfgs"`, `max_iter=1000`, `random_state=42`) evaluated with leak-free nested-CV `(t1, t2)` thresholds on the locked 5-fold CV splits:

| Exp ID | BGE | C | Train Macro F1 | Val Macro F1 | Medium F1 | Train–Val Gap | QWK | Severe Err % | Tracker Decision |
| --- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| Step 1 Baseline LR (`v2_base_lr_ordinal`) | Yes | 0.50 | 0.7891 | 0.6702 ± 0.0046 | 0.5513 | 0.1189 | 0.6800 | 3.12% | `baseline` |
| Step 2 Clean+Domain LR (`v2_step2_lr_clean_domain`) | Yes | 0.50 | 0.7811 | 0.6564 ± 0.0068 | 0.5347 | 0.1247 | 0.6676 | 3.11% | `revert` |
| `v2_step3_lr_nobge_c015` | No | 0.15 | 0.6988 | 0.6387 ± 0.0047 | 0.5177 | 0.0601 | 0.6424 | 3.59% | `revert` |
| `v2_step3_lr_nobge_c020` | No | 0.20 | 0.7166 | 0.6441 ± 0.0067 | 0.5200 | 0.0725 | 0.6505 | 3.52% | `revert` |
| `v2_step3_lr_nobge_c025` | No | 0.25 | 0.7293 | 0.6475 ± 0.0064 | 0.5240 | 0.0818 | 0.6552 | 3.41% | `revert` |
| `v2_step3_lr_nobge_c030` | No | 0.30 | 0.7422 | 0.6501 ± 0.0060 | 0.5388 | 0.0921 | 0.6575 | 2.98% | `revert` |
| `v2_step3_lr_bge_c015` | Yes | 0.15 | 0.7028 | 0.6452 ± 0.0056 | 0.5211 | 0.0576 | 0.6505 | 3.62% | `revert` |
| `v2_step3_lr_bge_c020` | Yes | 0.20 | 0.7194 | 0.6479 ± 0.0056 | 0.5231 | 0.0716 | 0.6541 | 3.58% | `revert` |
| `v2_step3_lr_bge_c025` | Yes | 0.25 | 0.7343 | 0.6501 ± 0.0067 | 0.5315 | 0.0842 | 0.6582 | 3.20% | `revert` |
| **`v2_step3_lr_bge_c030` (Winner)** | **Yes** | **0.30** | **0.7461** | **0.6553 ± 0.0054** | **0.5499** | **0.0907** | **0.6630** | **2.76%** | **`keep`** |

### A. Train vs. CV Validation Accuracy Comparison (Held-Out Test Untouched)

| Exp ID | BGE | C | Train Acc (5-Fold) | Val Acc (5-Fold) | OOF Acc | Train–Val Acc Gap | Held-Out Test (`taco_test.csv`) |
| --- | :---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `v2_base_lr_ordinal` | Yes | 0.50 | — *(not logged in Step 1)* | 0.6689 ± 0.0040 | 0.6689 | — | Locked (untouched) |
| `v2_step2_lr_clean_domain` | Yes | 0.50 | — *(not logged in Step 2)* | 0.6546 ± 0.0076 | 0.6546 | — | Locked (untouched) |
| `v2_step3_lr_nobge_c015` | No | 0.15 | 0.6976 ± 0.0020 | 0.6370 ± 0.0047 | 0.6370 | 0.0606 | Locked (untouched) |
| `v2_step3_lr_nobge_c020` | No | 0.20 | 0.7160 ± 0.0011 | 0.6428 ± 0.0071 | 0.6428 | 0.0732 | Locked (untouched) |
| `v2_step3_lr_nobge_c025` | No | 0.25 | 0.7287 ± 0.0018 | 0.6461 ± 0.0071 | 0.6461 | 0.0826 | Locked (untouched) |
| `v2_step3_lr_nobge_c030` | No | 0.30 | 0.7400 ± 0.0018 | 0.6463 ± 0.0061 | 0.6463 | 0.0937 | Locked (untouched) |
| `v2_step3_lr_bge_c015` | Yes | 0.15 | 0.7023 ± 0.0015 | 0.6442 ± 0.0059 | 0.6442 | 0.0582 | Locked (untouched) |
| `v2_step3_lr_bge_c020` | Yes | 0.20 | 0.7192 ± 0.0023 | 0.6471 ± 0.0052 | 0.6471 | 0.0721 | Locked (untouched) |
| `v2_step3_lr_bge_c025` | Yes | 0.25 | 0.7328 ± 0.0021 | 0.6475 ± 0.0070 | 0.6475 | 0.0852 | Locked (untouched) |
| **`v2_step3_lr_bge_c030` (Winner)** | **Yes** | **0.30** | **0.7429 ± 0.0019** | **0.6505 ± 0.0054** | **0.6505** | **0.0924** | **Locked (untouched)** |

### B. Default `(t1=0.50, t2=0.50)` vs. Nested-CV & Ordinal Probability Diagnostics

| Exp ID | Def(0.50) Val F1 | Def(0.50) Med F1 | Def(0.50) Val Acc | Nested Val F1 | Nested Cutoffs (Median) | Log-Loss `p1` | Log-Loss `p2` | Brier `p1` | Brier `p2` | Mono Viol % (`p2 > p1`) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `v2_base_lr_ordinal` | — | — | — | 0.6702 | `(0.58, 0.42)` | 0.3469 | 0.4193 | 0.1090 | 0.1385 | 0.47% |
| `v2_step2_lr_clean_domain` | — | — | — | 0.6564 | `(0.58, 0.42)` | 0.3552 | 0.4259 | 0.1119 | 0.1414 | 0.55% |
| `v2_step3_lr_nobge_c015` | 0.6271 | 0.5545 | 0.6183 | 0.6387 | `(0.54, 0.42)` | 0.3866 | 0.4457 | 0.1221 | 0.1476 | 0.07% |
| `v2_step3_lr_nobge_c020` | 0.6343 | 0.5590 | 0.6255 | 0.6441 | `(0.56, 0.42)` | 0.3786 | 0.4401 | 0.1194 | 0.1458 | 0.10% |
| `v2_step3_lr_nobge_c025` | 0.6384 | 0.5595 | 0.6298 | 0.6475 | `(0.56, 0.40)` | 0.3728 | 0.4364 | 0.1175 | 0.1446 | 0.16% |
| `v2_step3_lr_nobge_c030` | 0.6428 | 0.5620 | 0.6342 | 0.6501 | `(0.56, 0.44)` | 0.3685 | 0.4334 | 0.1161 | 0.1436 | 0.20% |
| `v2_step3_lr_bge_c015` | 0.6313 | 0.5577 | 0.6224 | 0.6452 | `(0.58, 0.42)` | 0.3824 | 0.4435 | 0.1206 | 0.1469 | 0.05% |
| `v2_step3_lr_bge_c020` | 0.6368 | 0.5591 | 0.6280 | 0.6479 | `(0.58, 0.42)` | 0.3746 | 0.4380 | 0.1180 | 0.1451 | 0.09% |
| `v2_step3_lr_bge_c025` | 0.6404 | 0.5602 | 0.6318 | 0.6501 | `(0.56, 0.42)` | 0.3689 | 0.4342 | 0.1161 | 0.1439 | 0.16% |
| **`v2_step3_lr_bge_c030`** | **0.6434** | **0.5615** | **0.6349** | **0.6553** | **`(0.56, 0.46)` (5/5 folds)** | **0.3646** | **0.4315** | **0.1148** | **0.1430** | **0.22%** |

**Key Sweep Takeaways:**
- **BGE Embeddings Help Consistently:** At every `C ∈ {0.15, 0.20, 0.25, 0.30}`, stacking `0.5 * L2(BGE 768)` improves Val Macro F1 (`+0.0026` to `+0.0065`), Val Accuracy (`+0.0014` to `+0.0072`), Medium F1 (`+0.0031` to `+0.0111`), and both `p1` and `p2` Log-loss/Brier scores.
- **Nested-CV Cutoffs Outperform Default `(0.50, 0.50)`:** Because `P(y >= 1) ≈ 0.688` and `P(y >= 2) ≈ 0.343`, default `(0.50, 0.50)` over-predicts Medium (`Def Med F1 = 0.5615`) at the expense of Easy/Hard recall (`Def Val F1 = 0.6434`, `Def Val Acc = 0.6349`). Leak-free nested-CV tuning lifts `v2_step3_lr_bge_c030` by **`+0.0119` Val Macro F1** (`0.6434 → 0.6553`) and **`+0.0156` Val Accuracy** (`0.6349 → 0.6505`), selecting the **exact same `(t1=0.56, t2=0.46)` cutoff unanimously across all 5/5 folds** (eliminating Step 2's cutoff jitter!).
- **Monotonicity Violations Slashed by >2×:** Stronger L2 regularization cuts `P(p2 > p1)` from `0.55%` (Step 2) and `0.47%` (Step 1) down to **`0.22%`** (`51 / 23,189` rows) at `C=0.30`, and as low as `0.05%` at `C=0.15`.

---

## 3. Vocabulary Shrinkage & Learned Weight Diagnostics

### A. Vocabulary Size Before vs. After Raising `min_df` (5-Fold Mean, In-Fold Fit Only)

| TF-IDF Block | Before (`min_df=2/5`) Uncapped | After (`min_df=5/10`) Uncapped | Uncapped Reduction | Before Capped (`max_features`) | After Capped (`max_features`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Title Word `(1,2)` | 8,720.8 | 2,671.4 | **−69.4%** | 3,000.0 | **2,671.4** |
| Description Word `(1,2)` | 201,057.4 | 68,616.8 | **−65.9%** | 20,000.0 | 20,000.0 |
| `char_wb` `(3,5)` | 104,625.4 | 65,674.4 | **−37.2%** | 20,000.0 | 20,000.0 |
| **Total TF-IDF** | **314,403.6** | **136,962.6** | **−56.4%** | **43,000.0** | **42,671.4** |

Raising `min_df` to `5` (word) and `10` (char) pruned **`177,441` rare noisy n-grams (−56.4%)** from the candidate vocabulary before capping (and dropped the `title` TF-IDF matrix below its 3,000 cap to `2,671.4` mean columns), ensuring every retained TF-IDF column appears in at least 5 (word) or 10 (char) training problems per fold.

### B. Formatting Shortcut Audit & Top Learned Weights (`v2_step3_lr_bge_c030`, 5-Fold Mean)

- **Formatting Shortcut Audit (Top ±100 Weights for `p1` and `p2`):** **PASSED — `0` hits.** Zero triple backticks (`` ``` ``), inline backticks (`` ` ``), section dividers (`-----`, `---`, `===`, `***`), Markdown headings (`##+`), bold markers (`**`), or HTML tags appear anywhere in the top ±100 learned weights.

#### Top v2 Domain Feature Weights (5-Fold Mean)

| Rank | `p1` Positive (Medium+Hard) | `w_p1` | `p1` Negative (Easy) | `w_p1` | `p2` Positive (Hard) | `w_p2` | `p2` Negative (Easy+Med) | `w_p2` |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| 1 | `avg_input_lines` | +0.4694 | `num_samples` | −0.5032 | `avg_input_lines` | +0.4909 | `io_multi_testcase` | −0.3474 |
| 2 | `algo_graph_tree` | +0.2903 | `io_multi_testcase` | −0.3886 | `desc_word_count` | +0.4442 | `avg_input_chars` | −0.2802 |
| 3 | `has_mod_998244353` | +0.2630 | `has_parsed_constraint` | −0.2156 | `avg_output_chars` | +0.2213 | `avg_output_lines` | −0.2212 |
| 4 | `algo_dp_prob` | +0.2419 | `bound_le_1e2` | −0.2123 | `has_mod_998244353` | +0.1840 | `has_parsed_constraint` | −0.1727 |
| 5 | `max_constraint_log10` | +0.2300 | `bound_1e3_to_1e4` | −0.1556 | `max_constraint_log10` | +0.1510 | `num_samples` | −0.1544 |
| 6 | `title_word_count` | +0.2131 | `avg_output_lines` | −0.1359 | `desc_chars_per_word` | +0.1504 | `bound_le_1e2` | −0.1224 |
| 7 | `desc_word_count` | +0.2053 | `bound_1e9_to_1e18` | −0.1321 | `algo_graph_tree` | +0.1486 | `bound_1e9_to_1e18` | −0.1050 |
| 8 | `count_le` | +0.1938 | `count_gt` | −0.1225 | `count_le` | +0.1382 | `count_gt` | −0.0933 |

#### Top Word TF-IDF Weights (5-Fold Mean)

| Rank | `p1` Positive (Medium+Hard) | `w_p1` | `p1` Negative (Easy) | `w_p1` | `p2` Positive (Hard) | `w_p2` | `p2` Negative (Easy+Med) | `w_p2` |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| 1 | `desc: input the` | +1.3839 | `desc: kata` | −1.6370 | `desc: input the` | +2.0772 | `desc: return` | −1.7018 |
| 2 | `desc: you are` | +1.3603 | `desc: sample` | −1.3998 | `title: ex` | +1.3756 | `desc: sample` | −1.5885 |
| 3 | `title: ii` | +1.3591 | `desc: examples` | −1.2720 | `desc: let` | +1.0991 | `desc: return the` | −1.0820 |
| 4 | `desc: are given` | +1.0724 | `desc: function` | −1.2561 | `desc: a_` | +1.0712 | `desc: sample output` | −1.0436 |
| 5 | `desc: a_` | +1.0043 | `desc: task` | −1.1814 | `desc: let be` | +1.0218 | `desc: sample input` | −0.9813 |
| 6 | `desc: nums` | +0.9939 | `desc: 100` | −1.1526 | `title: hard` | +0.9797 | `desc: 100` | −0.9661 |
| 7 | `desc: example input` | +0.9622 | `desc: this kata` | −1.1239 | `desc: output print` | +0.9734 | `desc: explanation` | −0.9256 |
| 8 | `desc: let` | +0.8917 | `desc: the test` | −0.9966 | `desc: be the` | +0.8489 | `desc: integer 10` | −0.8219 |
| 9 | `desc: be the` | +0.8375 | `desc: sample output` | −0.9817 | `desc: you are` | +0.8262 | `desc: kata` | −0.8191 |
| 10 | `desc: 000` | +0.8262 | `desc: should return` | −0.9709 | `title: ioi` | +0.8171 | `title: find` | −0.8050 |
| 11 | `desc: 109` | +0.7771 | `desc: integer 10` | −0.9430 | `desc: 105` | +0.7992 | `desc: 1000` | −0.8038 |
| 12 | `desc: 105` | +0.7752 | `desc: sample input` | −0.9206 | `desc: 109` | +0.7263 | `title: get` | −0.7753 |

**Signal Interpretation:**
- **Algorithmic & constraint features rank directly at the top** of the domain weights for both thresholds: `algo_graph_tree`, `algo_dp_prob`, `has_mod_998244353`, `max_constraint_log10`, `count_le`, `desc_chars_per_word`, and `avg_input_lines` strongly drive higher difficulty, while small-scale bounds (`bound_le_1e2`, `100`, `1000`, `integer 10`) and `io_multi_testcase` push toward lower difficulty.
- **Formatting shortcuts are 100% eliminated** from both word and `char_wb` blocks (e.g., `char_wb` top positive signals are math/indexed notation like `' k '`, `' f('`, `' m '`, `'sub'`, `'a_{'`, `' ⋅ '`). Natural platform vocabulary differences (e.g., function-signature exercises using `return`/`function`/`kata` vs. competitive-programming statements using `input the`/`ioi`/`105`/`109`) remain as expected lexical properties of the statements themselves.

---

## 4. Verdict & Step 6 Handoff

### Verdict: **Overfitting Gap Substantially Narrowed — Winner Kept for Step 6**

1. **Overfitting Gap Narrowed Clearly:**
   - Compared to **Step 2 Clean+Domain LR (`C=0.50`, `min_df=2/5`)**, the winning regularized model **`v2_step3_lr_bge_c030`** (`C=0.30`, `min_df=5/10`) cuts the **Train–Val Macro F1 gap by `−0.0340` (`0.1247 → 0.0907`, a `−27.3%` relative reduction)** while simultaneously:
     - **Lifting Medium F1 by `+0.0152`** (`0.5347 → 0.5499`),
     - **Cutting Severe Error Rate by `−0.35 pp`** (`3.11% → 2.76%` — the lowest severe error rate of any standalone model in v2, even beating Step 1's ensemble at `2.79%`),
     - **Stabilizing CV variance** (`±0.0068 → ±0.0054`) and **achieving 5/5 unanimous cutoffs `(0.56, 0.46)`**,
     - **Cutting monotonicity violations by 2.5×** (`0.55% → 0.22%`),
     - While keeping Val Macro F1 essentially flat (`0.6564 → 0.6553`, `−0.0011` on shortcut-free text).
   - Compared to **Step 1 Baseline LR (`v2_base_lr_ordinal`)**, the Train–Val gap drops by **`−0.0281` (`0.1189 → 0.0907`, `−23.7%` relative)** and Severe Error Rate improves from `3.12% → 2.76%` (`−0.36 pp`); the `−0.0149` Val Macro F1 delta (`0.6702 → 0.6553`) reflects the documented Step 2 "shortcut tax" from stripping Markdown/HTML source fingerprints (` ``` `, `` ` ``, `-----Section-----`) out of `char_wb`.
2. **Exact Artifacts Ready for Step 6 Calibration & Ensembling:**
   - **OOF Cumulative Probabilities (`(23189, 2)`, `float32`, `[p1, p2]`):** `results/v2_oof/v2_step3_lr_best_oof.npy`
   - **Companion 3-Class OOF Probabilities (`(23189, 3)`, `float32`):** `results/v2_oof/v2_step3_lr_bge_c030_oof.npy`
   - **Exact Configuration & Metrics JSON:** `results/v2_oof/v2_step3_lr_best_config.json`
   - **Tracker Row:** `v2_step3_lr_bge_c030` logged in `results/v2_experiment_tracker.csv` with `decision="keep"` (all other 7 Step 3 sweep rows logged with `decision="revert"`).
