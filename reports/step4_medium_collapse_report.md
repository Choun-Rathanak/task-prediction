# Step 4 Report — Fixing Medium Collapse: Class-Weight Audit, Ordinal Classification & Decision-Threshold Tuning

**Notebook:** `notebooks/09_step4_medium_collapse_and_ordinal.ipynb`  
**Cached Embeddings Used:** `artifacts/train_bge_head_tail.npy` (loaded directly from disk in 0.02 s; never recomputed)  
**Metrics Artifact:** `results/step4_medium_results.json`  
**Comparison Chart:** `reports/step4_medium_comparison.png`  

### Fairness & Leakage Guardrails
- **Dataset:** Exact same **Full-Data Merged 3-Class** training split (**23,189 rows**: Easy = 7,243, Medium = 8,000, Hard = 7,946) in identical row order to Steps 1–3.
- **Feature Pipeline & Classifier:** Exact winning Step 3 **`4b. Full Hybrid`** pipeline (`title` Word TF-IDF + `description` Word TF-IDF + raw `char_wb (3,5)` TF-IDF + 21 raw domain/`sample_io` numeric features + L2-normalized Head+Tail BGE embeddings with `dense_scale=0.5`), paired strictly with **`LogisticRegression(C=0.50)`** (`LinearSVC` dropped).
- **CV Split & Zero Leakage:** Exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — Step 3 Winning Baseline reproduced identically (`Val Macro F1 = 0.6659`, `Medium F1 = 0.5469`, `QWK = 0.6610`). Every preprocessing transformer (`TfidfVectorizer`, `SimpleImputer`, `FunctionTransformer(np.log1p)`, `StandardScaler`, `Normalizer`) was fitted strictly inside each outer and inner training fold. All thresholds `(t1, t2)` and multipliers `m_med` were tuned strictly on **inner 3-fold out-of-fold validation predictions** inside each outer training fold (never on overconfident in-sample train predictions).
- **Held-Out Test Set:** `data/processed/taco_test.csv` (and `taco_val.csv`) remained **completely untouched** (0 overlapping descriptions verified by assertion).

---

## 1. Class-Weight Audit (`balanced` vs. `None`)

Because Medium is the largest class in the merged 3-class split, `class_weight="balanced"` (`n_samples / (3 * class_count)`) inadvertently penalized Medium relative to Easy and Hard:

| Class | Count | Share (%) | `class_weight="balanced"` | `class_weight=None` |
| --- | ---: | ---: | ---: | ---: |
| Easy | 7,243 | 31.23% | **1.0672** *(highest)* | 1.0000 |
| **Medium** | **8,000** | **34.50%** | **0.9662** *(lowest!)* | 1.0000 |
| Hard | 7,946 | 34.27% | 0.9728 | 1.0000 |

Simply removing `class_weight="balanced"` (`class_weight=None`) immediately lifted **Medium Recall** by **+1.45 pp** (`50.86% → 52.31%`), **Medium F1** by **+0.60 pp** (`0.5469 → 0.5529`), and **Val Macro F1** by **+0.11 pp** (`0.6659 → 0.6670`), with negligible drops on Easy F1 (`−0.19 pp`) and Hard F1 (`−0.08 pp`).

---

## 2. Head-to-Head 5-Fold CV Comparison (All 6 Approaches)

| Approach | Train Macro F1 | Val Macro F1 (mean ± std) | Δ Val F1 | Easy F1 | Medium Recall | Medium F1 | Δ Med F1 | Hard F1 | QWK (mean ± std) | % ±1 Adjacent Errors | % Severe Easy↔Hard |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1. Step 3 Hybrid Baseline (`balanced`) | 0.8511 ± 0.0009 | 0.6659 ± 0.0066 | 0.0000 | 0.7526 | 0.5086 | 0.5469 | 0.0000 | 0.6982 | 0.6610 ± 0.0065 | 29.07% | 4.22% |
| 2. Uniform Weights Baseline (`None`) | 0.8527 ± 0.0026 | 0.6670 ± 0.0087 | +0.0011 | 0.7507 | 0.5231 | 0.5529 | +0.0060 | 0.6974 | 0.6603 ± 0.0060 | 29.18% | 4.12% |
| 3. Fix A1: Ordinal Binary Split (Default) | 0.8076 ± 0.0026 | 0.6695 ± 0.0089 | +0.0036 | 0.7500 | 0.5476 | 0.5615 | +0.0146 | 0.6972 | 0.6650 ± 0.0048 | 29.51% | 3.71% |
| **4. Fix A2: Ordinal Binary Split (Inner-CV Tuned)** | **0.7903 ± 0.0033** | **0.6703 ± 0.0066** | **+0.0043** | **0.7559** | **0.5316** | **0.5511** | **+0.0042** | **0.7038** | **0.6794 ± 0.0049** | **29.88%** | **3.20%** |
| 5. Fix B1: Best Custom Weight (`Med=1.15`) | 0.8607 ± 0.0015 | 0.6660 ± 0.0080 | +0.0000 | 0.7444 | 0.5647 | **0.5653** | **+0.0184** | 0.6881 | 0.6567 ± 0.0054 | 29.95% | 3.73% |
| 6. Fix B2: Post-hoc Multiplier (Inner-CV, `None`) | 0.8542 ± 0.0030 | 0.6672 ± 0.0088 | +0.0013 | 0.7469 | 0.5495 | 0.5614 | +0.0145 | 0.6933 | 0.6595 ± 0.0063 | 29.61% | 3.84% |

### Additional Sweep & Tuning Diagnostics
- **Fix A (Frank & Hall Ordinal Details):** Training the two cumulative binary models (`M1: y >= Medium`, `M2: y >= Hard`) unweighted (`class_weight=None`) preserved calibrated posterior probabilities with only a **0.47%** crossing rate (`P(y >= Hard) > P(y >= Medium)`). Across the 5 outer folds, inner 3-fold OOF cutoff tuning was remarkably stable: `t1 ∈ {0.58, 0.60}` (median **`0.58`**) and `t2 ∈ {0.42, 0.44}` (median **`0.42`**). Both ordinal models also slashed the Train–Val overfitting gap from **0.1852** (baseline) to **0.1380** (A1) and **0.1201** (A2).
- **Fix B1 Full Custom Weight Sweep (`{1.15, 1.25, 1.35}`):**
  - `w_med = 1.15`: Val Macro F1 `0.6660`, Medium Recall `56.47%`, Medium F1 `0.5653`, Easy F1 `0.7444`, Hard F1 `0.6881`, QWK `0.6567`.
  - `w_med = 1.25`: Val Macro F1 `0.6648`, Medium Recall `58.91%`, Medium F1 `0.5720`, Easy F1 `0.7401`, Hard F1 `0.6825`, QWK `0.6542`.
  - `w_med = 1.35`: Val Macro F1 `0.6622`, Medium Recall `60.75%`, Medium F1 `0.5748`, Easy F1 `0.7353`, Hard F1 `0.6765`, QWK `0.6517`.
- **Fix B2 Post-hoc Multiplier Diagnostics:** On the winning Section 1 multiclass base (`class_weight=None`), inner 3-fold CV selected gentle multipliers `m_med ∈ {1.00, 1.05, 1.10, 1.15}` (median **`1.05`**), reaching `Val Macro F1 = 0.6672 ± 0.0088`. Aggressive multipliers (`1.25–1.50`) degraded inner OOF Macro F1 monotonically from `0.6563` down to `0.6441`. (For completeness, running Fix B2 on the `balanced` base reached `0.6660 ± 0.0068`.)

---

## 3. Plain-English Summary & Recommendation

### 1. Which fix gave the biggest boost to Medium F1 and Overall Macro F1?
- **Biggest Overall Macro F1 & QWK winner — Fix A2: Ordinal Binary Split (Inner-CV Threshold-Tuned):**  
  Lifted **Val Macro F1** from `0.6659 ± 0.0066` to **`0.6703 ± 0.0066`** (**+0.44 pp** — more than 4× the +0.10 pp gain from adding BGE embeddings in Step 3!), jumped **QWK** by **+1.84 pp** (`0.6610 → 0.6794 ± 0.0049`), and cut **severe Easy↔Hard (±2) mistakes by 24.3%** (`4.22% [979] → 3.20% [741]`, so **90.3%** of all remaining errors are benign ±1 adjacent boundary errors).
- **Biggest raw Medium F1 gain — Fix B1 (Custom Weight `Med=1.15`) & Fix A1 (Default Ordinal):**  
  `Fix B1 (Med=1.15)` raised Medium F1 the most (**`0.5653`**, **+1.84 pp**, Recall **`56.47%`**), closely followed by **Fix A1: Ordinal Default** (**`0.5615`**, **+1.46 pp**, Recall **`54.76%`**) and **Fix B2: Post-hoc Multiplier** (**`0.5614`**, **+1.45 pp**, Recall **`54.95%`**). However, **Fix A1** achieved that Medium F1 surge while also lifting **Overall Val Macro F1 to `0.6695`** (**+0.36 pp**) and **QWK to `0.6650`**, whereas Fix B1 left Overall Macro F1 completely flat (`0.6660`).

### 2. Did improving Medium Recall hurt Easy or Hard F1 too much, or was it a net win?
It depended sharply on **how** Medium Recall was boosted:
- **Multiclass nudging (Fix B1 & Fix B2) was largely zero-sum:** Because standard 3-class softmax ignores the ordering `Easy < Medium < Hard`, forcing it to predict more Medium via custom weights (`Fix B1`) or multipliers (`Fix B2`) improved Medium F1 (+1.45 to +1.84 pp) **at the direct expense of Easy F1 (−0.57 to −0.82 pp) and Hard F1 (−0.49 to −1.01 pp)**, causing QWK to *drop* (`0.6610 → 0.6567–0.6595`) and leaving Overall Macro F1 barely changed (`+0.00 to +0.13 pp`).
- **Ordinal classification (Fix A1 & Fix A2) was an unambiguous net win:**
  - **Fix A1 (Default Ordinal)** gained **+3.90 pp Medium Recall** and **+1.46 pp Medium F1** while barely touching Easy F1 (`−0.26 pp`) or Hard F1 (`−0.10 pp`), yielding a clean **+0.36 pp Val Macro F1** and **+0.40 pp QWK** gain.
  - **Fix A2 (Inner-CV Threshold-Tuned Ordinal)** achieved a **true Pareto improvement across every single class simultaneously**: Easy F1 **+0.33 pp** (`0.7526 → 0.7559`), Medium F1 **+0.42 pp** (`0.5469 → 0.5511`, Recall **+2.30 pp**), Hard F1 **+0.56 pp** (`0.6982 → 0.7038`), Overall Macro F1 **+0.44 pp** (`0.6659 → 0.6703`), and QWK **+1.84 pp** (`0.6610 → 0.6794`).

### 3. Which exact configuration should we carry forward into Step 5 (LightGBM + Ensembling)?
Carry forward **Fix A2 — Frank & Hall Ordinal `4b. Full Hybrid` Logistic Regression**:
- **Features:** Winning Step 3 `4b. Full Hybrid` pipeline (`title` Word TF-IDF + `description` Word TF-IDF + raw `char_wb (3,5)` TF-IDF + 21 raw domain/`sample_io` numeric features + L2-normalized cached Head+Tail BGE embeddings with `dense_scale=0.5`), all fit strictly inside each fold.
- **Model:** Two unweighted cumulative binary `LogisticRegression(C=0.50, class_weight=None, max_iter=1000, random_state=42)` classifiers:
  - **Model 1:** $p_1 = P(y \ge \text{Medium})$
  - **Model 2:** $p_2 = P(y \ge \text{Hard})$
- **Decision Rule & Ensembling Hook for Step 5:**
  - As a standalone linear model, use inner-CV tuned ordinal cutoffs (**median `t1 = 0.58, t2 = 0.42`**) — delivering **`Val Macro F1 = 0.6703 ± 0.0066`**, **`QWK = 0.6794 ± 0.0049`**, and only **`3.20%`** severe Easy↔Hard errors.
  - For **Step 5 Ensembling with LightGBM**, export both the calibrated **cumulative probabilities `(p1, p2)`** and the renormalized **3-class ordinal probabilities `[1 - p1, max(0, p1 - p2), p2]`** (plus optionally uniform multiclass LR probabilities for extra diversity), blend them with LightGBM's out-of-fold predictions (which can also use an ordinal or regression objective on the 21 domain features + SVD/BGE embeddings), and tune the final ordinal cutoffs `(t1, t2)` **once** on the blended out-of-fold probabilities via inner CV.
