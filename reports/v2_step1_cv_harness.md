# v2 Step 1 — Locked Leak-Free 5-Fold CV Harness & Row-0 Baselines (3-Class Only)

**Notebook:** `notebooks/12_v2_step1_lock_cv_harness.ipynb`  
**Shared Harness Module:** `src/v2_cv_harness.py`  
**Locked Fold Assignments:** `artifacts/v2_cv_folds.npy` & `artifacts/v2_cv_folds.csv`  
**Experiment Tracker CSV:** `results/v2_experiment_tracker.csv`  
**OOF Probability Directory:** `results/v2_oof/`  

---

## 1. Dataset Parity & Zero-Leakage Guardrails

- **Held-Out Test Set Untouched:** `data/processed/taco_test.csv` (and `data/processed/taco_val.csv`) were **never opened, read, or evaluated**. Training rows are reconstructed identically to v1 Steps 1–5 (`23,189` rows) using only `data/processed/taco_clean_combined.csv`, `data/processed/taco_train.csv`, and `data/processed/taco_preprocessed.csv` (whose description keys cover train+val+test).
- **Cached Embeddings Reused:** `artifacts/train_bge_head_tail.npy` (`shape=(23189, 768)`, `float32`, unit L2-normalized) loaded directly from disk.
- **Strictly 3-Class Target (`y_3class`):**
  - `0 = Easy (7,243)`
  - `1 = Medium (8,000)`
  - `2 = Hard (7,946)`
- **Strict In-Fold Preprocessing:** All TF-IDF vectorizers (`title`, `description`, raw `char_wb`), `SimpleImputer(median)`, `log1p`, `StandardScaler`, `Normalizer(l2)`, and `TruncatedSVD(100)` were fitted strictly on each outer training fold (`tr_idx`). LightGBM used a leak-free stratified 15% inner early-stopping split (`random_state=42 + fold`) and reported Train Macro F1 strictly on the 85% fitted subset (`X_fit`). Blend weights and ordinal cutoffs `(t1, t2)` were tuned strictly via nested CV on the other 4 folds (`folds != k`).

---

## 2. Locked 5-Fold Split Verification (3-Class Stratified)

Splits were generated with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified strictly on the **3-class target `y_3class` (`Easy=0 / Medium=1 / Hard=2`)**.

### Sanity Checks
- **Zero train/val overlap:** Passed across all 5/5 folds (`len(set(tr_idx) & set(va_idx)) == 0`).
- **Full disjoint coverage:** Passed — union of all 5 validation folds covers all `23,189` training rows exactly once.
- **Round-trip loader verification:** Passed — `load_v2_folds(expected_len=23189)` matches generated fold assignments identically and raises errors on missing file or length mismatch.
- **Stratification balance:** Passed — every 3-class label differs by at most 1 sample across folds (and exact 1,600 Medium samples per fold).

### Per-Fold 3-Class (`Easy=0 / Medium=1 / Hard=2`) Distribution

| Fold | 0 (`Easy`) | 1 (`Medium`) | 2 (`Hard`) | Total |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1,449 | 1,600 | 1,589 | 4,638 |
| 1 | 1,449 | 1,600 | 1,589 | 4,638 |
| 2 | 1,449 | 1,600 | 1,589 | 4,638 |
| 3 | 1,448 | 1,600 | 1,590 | 4,638 |
| 4 | 1,448 | 1,600 | 1,589 | 4,637 |
| **Total** | **7,243** | **8,000** | **7,946** | **23,189** |

---

## 3. Row-0 Baselines on Locked v2 Folds

All unmodified v1 baseline models were executed on `artifacts/v2_cv_folds.npy` and logged into `results/v2_experiment_tracker.csv` with `decision="baseline"`:

| Branch | Train Macro F1 | Val Macro F1 | Medium F1 | Train–Val Gap | QWK | Severe Err % |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| TF-IDF + Numeric LR (v1 Step 2 Sparse) | 0.8478 | 0.6649 ± 0.0075 | 0.5449 | 0.1829 | 0.6604 | 4.23% |
| Ordinal Hybrid LR (v1 Step 4 Fix A2) | 0.7891 | 0.6702 ± 0.0046 | 0.5513 | 0.1189 | 0.6800 | 3.12% |
| LightGBM-Ordinal (v1 Step 5, leaves=31) | 0.9937 | 0.6588 ± 0.0065 | 0.5599 | 0.3349 | 0.6532 | 3.39% |
| Weighted Ordinal Blend (v1 Step 5 LR + LGBM) | 0.8768 | 0.6739 ± 0.0047 | 0.5538 | 0.2029 | 0.6893 | 2.79% |

- **Exact v1 parity:** Every Row-0 baseline matches Step 5 CV metrics to 4 decimal places (`0.6649` Sparse LR, `0.6702` Ordinal Hybrid LR, `0.6588` LGBM-Ordinal, `0.6739` Weighted Ordinal Blend).
- **Tracker `exp_id`s logged:** `v2_base_lr_sparse`, `v2_base_lr_ordinal`, `v2_base_lgb_ordinal`, `v2_base_ensemble_ordinal`.
- **Blend diagnostic:** Strict nested CV selected `w_lr ∈ {0.60, 0.70, 0.80}` (median `0.70`), `t1 = 0.58` on 5/5 folds, and `t2 ∈ {0.42, 0.44}` (median `0.42`). Fixed v1 constants (`0.70/0.30, t1=0.58, t2=0.42`) achieved `Val Macro F1 = 0.6756 ± 0.0041`, `QWK = 0.6907`, `Severe = 2.88%`.
- **Overfitting target for subsequent v2 steps:** Standalone LightGBM-Ordinal shows a `0.3349` Train–Val Macro F1 gap (`0.9937` train vs `0.6588` val), pulling the ensemble gap to `0.2029` vs Ordinal Hybrid LR's `0.1189`.

---

## 4. Exact Locked Paths Required by All Subsequent v2 Steps

Every downstream v2 experiment (LR, LightGBM, ModernBERT, and ensembles) **must** import and reuse these exact files (all paths relative to `task-prediction/`):

| Purpose | Exact Path |
| --- | --- |
| Locked 5-fold assignments (NumPy) | `artifacts/v2_cv_folds.npy` (`shape=(23189,)`, `int32`) |
| Locked 5-fold assignments (CSV audit) | `artifacts/v2_cv_folds.csv` (`row_idx, problem_id, y_3class, label_name, fold`) |
| Shared evaluation & tracking module | `src/v2_cv_harness.py` (`load_v2_folds`, `compute_3class_metrics`, `log_v2_experiment`, `load_v2_training_data`, `evaluate_cv_predictions`) |
| Experiment tracker CSV | `results/v2_experiment_tracker.csv` |
| Saved OOF probability arrays | `results/v2_oof/<exp_id>_oof.npy` (`(23189, 3)` `float32`, plus companion `*_cumul_oof.npy` for ordinal branches) |
| Cached Head+Tail BGE embeddings | `artifacts/train_bge_head_tail.npy` (`(23189, 768)` `float32`) |
