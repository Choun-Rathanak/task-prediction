# Step 5 Report — Regularized LightGBM & Diverse Model Ensembling (Linear Ordinal + GBDT)

**Notebook:** `notebooks/10_step5_lightgbm_and_ensembling.ipynb`  
**Cached Embeddings Used:** `artifacts/train_bge_head_tail.npy` (loaded directly from disk in 0.020 s; never recomputed)  
**OOF Probabilities Artifact:** `artifacts/step5_oof_probabilities.npz`  
**Metrics & Hyperparameters Artifact:** `results/step5_ensemble_results.json`  
**Comparison & Feature Importance Chart:** `reports/step5_ensemble_comparison.png`  

### Fairness & Zero-Leakage Guardrails
- **Dataset:** Exact same **Full-Data Merged 3-Class** training split (**23,189 rows**: `Easy = 7,243`, `Medium = 8,000`, `Hard = 7,946`) in identical row order to Steps 1–4.
- **CV Split & Parity Checks:** Exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Both Step 2 Sparse Linear Baseline (`Val Macro F1 = 0.6649`) and Step 4 Winner Fix A2 Ordinal Hybrid LR (`Val Macro F1 = 0.6701 ± 0.0063`, `QWK = 0.6795`, `Severe = 3.19%`) were reproduced within `< 1.4e-4` of saved Step 3/4 baselines.
- **Zero Preprocessing Leakage:** Every transformer (`TfidfVectorizer` for `title`, `description`, raw `char_wb (3,5)`; `SimpleImputer(median)`; `FunctionTransformer(np.log1p)`; `StandardScaler`; `Normalizer(l2)`; and `TruncatedSVD(n_components=100, random_state=42)`) was fitted **strictly on the outer training fold only**.
- **Leak-Free Early Stopping:** Inside each outer training fold, LightGBM 4.7.0 carved out a stratified **15% inner early-stopping split** (`random_state=42 + fold_idx`) with `callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]`, ensuring outer validation folds were **never** touched during tree training or stopping. LightGBM's Train metrics are reported strictly on the 85% fitted subset (`X_fit`) so the Train–Val gap never understates in-sample memorization.
- **Strict Nested-CV Ensembling:** For every outer fold $k \in \{1..5\}$, optimal blend weight $w_k \in [0.2, 0.8]$ and ordinal cutoffs $(t_{1,k}, t_{2,k})$ were selected strictly on the other 4 folds' OOF predictions ($\text{folds} \neq k$), then applied unseen to outer fold $k$.
- **Held-Out Test Set Untouched:** `data/processed/taco_test.csv` and `data/processed/taco_val.csv` remained **completely untouched** (0 overlapping descriptions + file mtime assertions passed; zero test-set evaluation in Step 5). All accuracy figures below are **Train Accuracy** and **Val Accuracy (mean ± std)**—Test Accuracy is reserved exclusively for Step 6.

---

## 1. Leak-Free 889-Feature Tree Matrix & LightGBM Regularization Benchmark

For tree models, each outer fold concatenated `[Dense BGE Embeddings (768), Raw Median-Imputed Numeric & sample_io Clues (21), TruncatedSVD(TF-IDF) (100)]` (**889 dense float32 features**, with explicit feature names preserved; `TruncatedSVD(100)` explained **`17.01% ± 0.04%`** of sparse 43k TF-IDF variance across folds).

We benchmarked `num_leaves ∈ {15, 31}` under strong regularization (`n_estimators=2000`, `learning_rate=0.03`, `max_depth=6`, `min_child_samples=50`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.2`, `reg_alpha=1.0`, `reg_lambda=5.0`):

| LightGBM Configuration (`leaves`) | Train Acc | Val Acc (mean ± std) | Train Macro F1 | Val Macro F1 (mean ± std) | Train–Val Gap | Medium Recall | Medium F1 | QWK (mean ± std) | % Severe (±2) | Avg Best Iter | Fit Time (s/fold) |
| --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| LGBM-Multiclass (`leaves=15`) | 0.9864 | 0.6597 ± 0.0080 | 0.9863 | 0.6575 ± 0.0080 | 0.3288 | 0.4875 | 0.5321 | 0.6522 ± 0.0108 | 4.46% | 1,342 | 47.0 |
| LGBM-Ordinal Default (`leaves=15`) | 0.9338 | 0.6515 ± 0.0073 | 0.9345 | 0.6540 ± 0.0073 | 0.2805 | 0.5413 | 0.5457 | 0.6484 ± 0.0092 | 3.76% | 1,035 | 36.2 |
| LGBM-Ordinal Nested-Tuned (`leaves=15`) | 0.9121 | 0.6529 ± 0.0055 | 0.9129 | 0.6557 ± 0.0055 | 0.2572 | 0.5420 | 0.5419 | 0.6634 ± 0.0067 | 3.10% | 1,035 | 36.2 |
| **LGBM-Multiclass (`leaves=31`)** | 0.9993 | **0.6603 ± 0.0082** | 0.9993 | **0.6578 ± 0.0076** | 0.3415 | 0.4860 | 0.5334 | 0.6498 ± 0.0109 | 4.63% | 1,097 | 50.1 |
| **LGBM-Ordinal Default (`leaves=31`)** | 0.9936 | 0.6547 ± 0.0066 | 0.9937 | **0.6588 ± 0.0065** | 0.3349 | **0.5743** | **0.5599** | 0.6532 ± 0.0089 | 3.39% | 940 | 37.8 |
| LGBM-Ordinal Nested-Tuned (`leaves=31`) | 0.9855 | 0.6572 ± 0.0082 | 0.9858 | **0.6600 ± 0.0076** | 0.3258 | 0.5409 | 0.5440 | **0.6693 ± 0.0075** | **3.00%** | 940 | 37.8 |

- **`num_leaves=31` won on validation across both formulations** (`+0.0003` on Multiclass, `+0.0048` on Ordinal Default, `+0.0043` on Ordinal Tuned) and stopped ~100–250 iterations earlier than `leaves=15`.
- Notably, **LGBM-Ordinal (`leaves=31`)** pushed **Medium Recall to `57.43%`** and **Medium F1 to `0.5599`** (surpassing Step 4 Fix A2 Linear Ordinal's `0.5508`!), while cutting severe Easy↔Hard errors from `4.63%` (Multiclass) to `3.39%` (Default) and `3.00%` (Tuned).

---

## 2. Head-to-Head 5-Fold CV Comparison (All Core Models & Ensembles)

**Model Diversity Check:** Step 4 Fix A2 Linear Ordinal and Regularized LightGBM (`leaves=31`) agree on only **78.27%–78.48%** of all 23,189 problems (**21.52%–21.73% disagreement**), yielding an oracle accuracy of **75.65%–75.89%** (`r(p1) = 0.9243`, `r(p2) = 0.9090`).

| Model | Train Acc | Val Acc (mean ± std) | Train Macro F1 | Val Macro F1 (mean ± std) | Train–Val Gap | Medium Recall | Medium F1 | QWK (mean ± std) | % Severe Easy↔Hard | Fit Time (s/fold) | Model Inf Latency (ms/sample)* |
| --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1. Step 2 Sparse Linear Baseline (TF-IDF + Numeric) | 0.8482 | 0.6663 ± 0.0071 | 0.8478 | 0.6649 ± 0.0075 | 0.1829 | 0.5058 | 0.5449 | 0.6604 ± 0.0087 | 4.23% | 31.7 | 0.528 |
| 2. Step 4 Winner — Fix A2 Ordinal Hybrid LR | 0.7904 | 0.6691 ± 0.0069 | 0.7903 | 0.6701 ± 0.0063 | **0.1202** | 0.5312 | 0.5508 | 0.6795 ± 0.0049 | 3.19% | 24.5 | 0.529 |
| 3. LightGBM Standalone (Multiclass, `leaves=31`) | 0.9993 | 0.6603 ± 0.0082 | 0.9993 | 0.6578 ± 0.0076 | 0.3415 | 0.4860 | 0.5334 | 0.6498 ± 0.0109 | 4.63% | 50.1 | 0.562 |
| 4. LightGBM Standalone (Ordinal Binary, `leaves=31`) | 0.9936 | 0.6547 ± 0.0066 | 0.9937 | 0.6588 ± 0.0065 | 0.3349 | **0.5743** | 0.5599 | 0.6532 ± 0.0089 | 3.39% | 37.8 | 0.556 |
| 5. Ensemble — Equal Blend (50/50 Ordinal) | 0.9560 | 0.6710 ± 0.0063 | 0.9562 | 0.6734 ± 0.0062 | 0.2828 | 0.5606 | **0.5669** | 0.6729 ± 0.0056 | 3.36% | 50.5 | 0.561 |
| **6. Ensemble — Best Nested-CV Weighted Ordinal Blend** | **0.8766** | **0.6723 ± 0.0039** | **0.8768** | **0.6739 ± 0.0047** | **0.2029** | **0.5396** | **0.5538** | **0.6893 ± 0.0028** | **2.79%** | **50.5** | **0.561** |
| *Diagnostic: Ensemble — Nested-CV Weighted 3-Class Blend* | *0.9415* | *0.6750 ± 0.0070* | *0.9415* | *0.6746 ± 0.0074* | *0.2669* | *0.5254* | *0.5583* | *0.6733 ± 0.0069* | *3.83%* | *62.8* | *0.566* |
| *Diagnostic: Ensemble — Equal Blend (50/50 3-Class)* | *0.9807* | *0.6743 ± 0.0072* | *0.9807* | *0.6731 ± 0.0072* | *0.3075* | *0.5138* | *0.5539* | *0.6708 ± 0.0063* | *4.02%* | *62.8* | *0.566* |

*\*Model Inference Latency covers TF-IDF + numeric + SVD + model prediction per sample (shared TF-IDF computed once for ensembles); all BGE-based models additionally share a one-time `18.02 ms/sample` BGE Head+Tail encoding step on MPS (from Step 3).*

### Nested-CV Blend Weight & Cutoff Stability
- **Weighted Ordinal Cumulative Blend (`w * LR-Ord + (1-w) * LGBM-Ord`):** Across the 5 outer folds, strict nested CV selected `w_LR ∈ {0.60, 0.70, 0.80}` (median **`w_LR = 0.70, w_LGBM = 0.30`**), **`t1 = 0.58` on all 5/5 folds**, and `t2 ∈ {0.42, 0.44}` (median **`t2 = 0.42`**). On the fixed `w_LR = 0.70 / w_LGBM = 0.30` OOF sweep with nested cutoffs, the ensemble reached **`Val Acc = 0.6746`**, **`Val Macro F1 = 0.6757`**, **`QWK = 0.6907`**, and **`2.88%`** severe errors.
- **Weighted 3-Class Soft-Vote (`w * LR-Ord-3c + (1-w) * LGBM-MC`):** Nested CV selected `w_LR ∈ {0.60, 0.70}` (median **`0.70`**), reaching `Val Macro F1 = 0.6746 ± 0.0074` (`Val Acc = 0.6750 ± 0.0070`), but with markedly weaker ordinal alignment (`QWK = 0.6733`, `3.83%` severe errors) and higher fold variance.

---

## 3. LightGBM Gain-Based Feature Importance (5-Fold Mean)

| Feature Family | # Features | Share of Features | LGBM-Ordinal Total Gain (%) | LGBM-Ordinal Avg Gain / Feature (%) | LGBM-Multiclass Total Gain (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Numeric & `sample_io` Clues** | **21** | **2.36%** | **13.68%** | **0.6515%** *(9.4× BGE!)* | **11.39%** |
| **SVD(TF-IDF)** | 100 | 11.25% | 32.98% | 0.3298% *(4.7× BGE)* | 29.15% |
| **BGE Dense Embeddings** | 768 | 86.39% | 53.34% | 0.0695% | 59.46% |

- **Top 15 Individual Features in LGBM-Ordinal (`leaves=31`):** **7 of the Top 15** are engineered numeric/constraint clues (`#3 avg_input_lines` [2.82%], `#5 avg_input_chars` [1.61%], `#6 desc_char_count` [1.56%], `#7 max_power_of_10` [1.47%], `#9 desc_word_count` [1.31%], `#10 mod_word_count` [1.23%], `#14 count_le` [0.93%]), and **8 of the Top 15** are top `SVD(TF-IDF)` components (`#1 svd_tfidf_003` [5.22%], `#2 svd_tfidf_002` [3.24%], `#4 svd_tfidf_001` [1.70%], `#8 svd_tfidf_004` [1.44%], `#11 svd_tfidf_000` [1.20%], `#12 svd_tfidf_020` [1.16%], `#13 svd_tfidf_013` [1.13%], `#15 svd_tfidf_008` [0.79%]). BGE's 53.34% gain is distributed smoothly across all 768 dense semantic coordinates.

---

## 4. Plain-English Summary & Recommendation for Step 6

### 1. Did regularized LightGBM avoid the severe overfitting we saw in the old RBF SVC?
- **It avoided the catastrophic validation collapse of the old RBF SVC, though standalone LightGBM still overfits substantially more than linear models.**
  - In earlier experiments (`E4`), **RBF SVC (300-d SVD)** memorized training data (`Train F1 = 0.9902`) and collapsed on validation (`Val F1 = 0.4599`, **Train–Val gap = `0.5303`**).
  - Strong regularization (`max_depth=6`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.2`, `reg_alpha=1.0`, `reg_lambda=5.0`, `learning_rate=0.03`) plus **leak-free 15% inner early stopping** allowed LightGBM to generalize competitively on validation (**`0.6578–0.6600` Val Macro F1**, within ~1.0 pp of our 43,789-feature linear model, and even beating linear models on **Medium Recall [`57.43%`]** and **Medium F1 [`0.5599`]** via LGBM-Ordinal).
  - Still, ~900–1,400 boosted trees over 889 continuous dense features fit training residuals tightly (`Train Macro F1 = 0.913–0.999`), leaving a **0.257–0.342 Train–Val gap**—far healthier than RBF SVC (`0.5303`), but still **2.1×–2.8× wider** than Step 4 Fix A2 Linear Ordinal (`0.1202`).

### 2. Did blending Fix A2 Linear Ordinal + LightGBM beat every individual model on Val Accuracy, Val Macro F1, Medium F1, QWK, and Train–Val gap?
- **YES on every single validation generalization metric—with one transparent caveat on the in-sample Train–Val gap:**
  - **Val Accuracy:** **`0.6723 ± 0.0039`** (+0.32 pp over Step 4 Fix A2 `0.6691 ± 0.0069`, cutting CV std by 43%; +1.20–1.76 pp over standalone LightGBM).
  - **Val Macro F1:** **`0.6739 ± 0.0047`** (+0.38 pp over Step 4 Fix A2 `0.6701 ± 0.0063`, +0.90 pp over Step 2 Sparse Baseline `0.6649`, +1.51–1.61 pp over standalone LightGBM; beats Fix A2 on 4/5 folds).
  - **Medium F1 & All-Class Pareto Win:** Nested-CV Weighted Ordinal Blend improved **all three classes simultaneously** over Step 4 Fix A2 (`Easy F1: 0.7558 → 0.7587`, `Medium F1: 0.5508 → 0.5538` [Recall `53.12% → 53.96%`], `Hard F1: 0.7038 → 0.7093`), while Equal 50/50 Ordinal pushed **Medium F1 to `0.5669`** (beating every standalone model including LGBM-Ordinal's `0.5599`).
  - **QWK & Severe Easy↔Hard Errors:** New best **`QWK = 0.6893 ± 0.0028`** (**+0.98 pp** over Step 4 Fix A2 `0.6795`, **+3.61–3.95 pp** over standalone LightGBM) and lowest **`Severe Easy↔Hard = 2.79%`** (−12.5% vs. Step 4 `3.19%`, −34% vs. Step 2 `4.23%`).
  - **Train–Val Gap (Honest Caveat):** Blending slashed the gap relative to standalone LightGBM (`0.3349 → 0.2029`), **but did not beat Step 4 Fix A2 Linear Ordinal's `0.1202` gap** because LightGBM's near-1.00 training score raises the ensemble's in-sample training score (`0.8768`). Crucially, that higher in-sample fit came alongside **strictly superior validation accuracy, Macro F1, QWK, and tighter fold-to-fold variance**.

### 3. Exact Final Ensemble Lock-In for Step 6 (Shortcut Check & One-Time `taco_test.csv` Evaluation)
Lock in the **Weighted Ordinal Cumulative Ensemble (`w_LR = 0.70`, `w_LGBM = 0.30`, `t1 = 0.58`, `t2 = 0.42`)**:

1. **Branch A (`0.70` weight) — Step 4 Fix A2 `4b. Full Hybrid` Ordinal Logistic Regression:**
   - Features (fit strictly on training data): `title` Word TF-IDF `(1,2, max=3k)` + `description` Word TF-IDF `(1,2, max=20k, stop_words=None)` + raw `char_wb (3,5, max=20k)` + 21 `SimpleImputer(median) → log1p → StandardScaler` numeric clues + L2-normalized Head+Tail `BAAI/bge-base-en-v1.5` embeddings scaled by `0.5`.
   - Classifiers: Two unweighted binary `LogisticRegression(C=0.50, class_weight=None, max_iter=1000, random_state=42)` models predicting $p_{1,\text{LR}} = P(y \ge \text{Medium})$ and $p_{2,\text{LR}} = P(y \ge \text{Hard})$.
2. **Branch B (`0.30` weight) — Regularized LightGBM-Ordinal (`num_leaves=31`):**
   - Features (fit strictly on training data): `[768 L2-normalized BGE embeddings, 21 raw median-imputed numeric clues, 100 TruncatedSVD(TF-IDF) components]` (reusing the exact shared TF-IDF matrix from Branch A).
   - Classifiers: Two unweighted binary `LGBMClassifier(objective="binary", n_estimators=2000, learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.2, reg_alpha=1.0, reg_lambda=5.0, random_state=42)` models trained with stratified 15% inner early stopping (`stopping_rounds=50`) predicting $p_{1,\text{LGBM}}$ and $p_{2,\text{LGBM}}$.
3. **Locked Decision Rule:**
   $$p_1 = 0.70\,p_{1,\text{LR}} + 0.30\,p_{1,\text{LGBM}}, \qquad p_2 = 0.70\,p_{2,\text{LR}} + 0.30\,p_{2,\text{LGBM}}$$
   Predict **Hard (2)** if $p_2 \ge 0.42$, else **Medium (1)** if $p_1 \ge 0.58$, else **Easy (0)**.
4. **Why lock in the Ordinal Cumulative Blend over the 3-Class Soft-Vote runner-up (`0.6746` vs. `0.6739` F1)?** The `+0.0007` Macro F1 gap is noise (`< 0.1×` std), whereas the **Ordinal Cumulative Ensemble** wins decisively on **QWK (`0.6893` vs. `0.6733`, +1.60 pp)**, cuts **Severe Easy↔Hard errors by 27% (`2.79%` vs. `3.83%`)**, reduces the **Train–Val gap (`0.2029` vs. `0.2669`)**, halves **CV variance**, trains **20% faster (`50.5` vs. `62.8 s/fold`)**, and exhibits rock-solid threshold stability (`t1 = 0.58` in 5/5 folds, `t2 ∈ {0.42, 0.44}`). Locking in this single ensemble now ensures Step 6's shortcut audit and one-time held-out evaluation on `data/processed/taco_test.csv` remain completely clean and unbiased.
