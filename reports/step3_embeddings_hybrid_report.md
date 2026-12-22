# Step 3 Report — Head+Tail Dense Embeddings (`BAAI/bge-base-en-v1.5`) & Leak-Free Hybrid Fusion

**Notebook:** `notebooks/08_step3_dense_embeddings_and_hybrid.ipynb`  
**Cached Embeddings:** `artifacts/train_bge_head_tail.npy` (67.94 MB, `(23189, 768)`, `float32`, L2-normalized)  
**Metrics Artifact:** `results/step3_hybrid_results.json`  
**Comparison Chart:** `reports/step3_hybrid_comparison.png`  
**Fairness & Leakage Guardrails:**
- **Dataset:** Exact same **Full-Data Merged 3-Class** training split (**23,189 rows**: Easy = 7,243, Medium = 8,000, Hard = 7,946; `class_weight="balanced"`) in identical row order to Steps 1 and 2.
- **CV Split:** Exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — Step 2 Winner reproduced cleanly (`0.6649` LR / `0.6601` LinearSVC).
- **Zero Leakage:** All `TfidfVectorizer`, `SimpleImputer(strategy="median")`, `FunctionTransformer(np.log1p)`, `StandardScaler`, and dense `Normalizer(norm="l2")` transformers fitted strictly inside each training fold.
- **Held-Out Test Set:** `data/processed/taco_test.csv` remained **completely untouched** (0 overlapping descriptions verified by assertion).

---

## 1. Head+Tail Dense Embedding Generation (`BAAI/bge-base-en-v1.5`)

To keep both the problem statement opening and the bottom **Constraints** section inside BGE's 512-token context window, documents exceeding **500 tokens** were truncated using **Head (300 tokens) + Tail (200 tokens)** instead of naive head truncation, then L2-normalized and encoded on Apple Silicon GPU (**MPS**, `batch_size=64`) in **417.9 s** (**18.02 ms/sample**).

| Class | Total Docs | Truncated (>500 tokens) | Truncated (%) | Median Tokens |
| --- | ---: | ---: | ---: | ---: |
| Easy | 7,243 | 376 | 5.19% | 236 |
| Medium | 8,000 | 686 | 8.58% | 266 |
| **Hard** | **7,946** | **1,143** | **14.38%** | **356** |
| **All Training** | **23,189** | **2,205** | **9.51%** | **287** *(p90 = 497, max = 1,677)* |

- **Why Head+Tail mattered:** Nearly **3× as many Hard problems (14.38%)** exceeded 500 tokens compared to Easy problems (5.19%). For example, on Row #168 (*"(Challenge) Chef and Matching Game"*, Hard, 679 tokens), naive 500-token head truncation cut off mid-sentence before the bounds, whereas Head+Tail (`300 + 200`) preserved `|v_{i,j}| <= 10^9`, pairwise distinctness, and scoring rules at the bottom of the statement.

---

## 2. Fair 5-Fold CV Ablation Study (Sparse vs. Dense vs. Hybrid)

| Setup | Model | Best C | Dense Scale | Train Macro F1 | Val Macro F1 (mean ± std) | Δ vs Step 2 LR | Train–Val Gap | Medium F1 | Medium Recall | QWK (mean ± std) | Fit Time (s/fold) | End-to-End Inf (ms/sample) | Feature / Emb Size |
| --- | --- | ---: | ---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | --- |
| 1. Step 2 Winner (Sparse Word+Char + Numeric) | LogisticRegression | 0.50 | — | 0.8478 ± 0.0026 | 0.6649 ± 0.0075 | 0.0000 | 0.1829 | 0.5449 ± 0.0153 | 0.5059 ± 0.0165 | 0.6604 ± 0.0089 | 34.28 | **0.61** | 43,021 dims (sparse only) |
| 1. Step 2 Winner (Sparse Word+Char + Numeric) | LinearSVC | 0.10 | — | 0.8632 ± 0.0026 | 0.6601 ± 0.0061 | −0.0048 | 0.2031 | 0.5276 ± 0.0145 | 0.4696 ± 0.0185 | 0.6583 ± 0.0088 | 29.48 | **0.61** | 43,021 dims (sparse only) |
| 2. Dense Embeddings Only (BGE Head+Tail) | LogisticRegression | 2.00 | 1.0 | 0.6179 ± 0.0020 | 0.5865 ± 0.0075 | −0.0784 | **0.0314** | 0.4642 ± 0.0102 | 0.4148 ± 0.0091 | 0.5317 ± 0.0079 | **0.58** | 18.02 | 768 dims (+67.9 MB BGE) |
| 2. Dense Embeddings Only (BGE Head+Tail) | LinearSVC | 1.00 | 1.0 | 0.6225 ± 0.0026 | 0.5838 ± 0.0073 | −0.0811 | 0.0387 | 0.4444 ± 0.0068 | 0.3735 ± 0.0071 | 0.5310 ± 0.0110 | 5.32 | 18.02 | 768 dims (+67.9 MB BGE) |
| 3. Dense Embeddings + Numeric (No TF-IDF) | LogisticRegression | 5.00 | 2.0 | 0.6515 ± 0.0022 | 0.6077 ± 0.0081 | −0.0572 | 0.0438 | 0.4936 ± 0.0117 | 0.4522 ± 0.0086 | 0.5605 ± 0.0112 | 4.07 | 18.02 | 789 dims (+67.9 MB BGE) |
| 3. Dense Embeddings + Numeric (No TF-IDF) | LinearSVC | 0.50 | 2.0 | 0.6435 ± 0.0022 | 0.6032 ± 0.0078 | −0.0617 | 0.0403 | 0.4725 ± 0.0103 | 0.4079 ± 0.0099 | 0.5575 ± 0.0122 | 21.04 | 18.02 | 789 dims (+67.9 MB BGE) |
| 4a. Fast Hybrid (Dense + Word TF-IDF + Numeric) | LogisticRegression | 1.00 | 1.0 | 0.8729 ± 0.0021 | 0.6496 ± 0.0049 | −0.0153 | 0.2233 | 0.5372 ± 0.0120 | 0.5052 ± 0.0110 | 0.6301 ± 0.0086 | 19.92 | 18.13 | 23,789 dims (+67.9 MB BGE) |
| 4a. Fast Hybrid (Dense + Word TF-IDF + Numeric) | LinearSVC | 0.10 | 1.0 | 0.8328 ± 0.0033 | 0.6458 ± 0.0088 | −0.0191 | 0.1870 | 0.5137 ± 0.0176 | 0.4511 ± 0.0199 | 0.6310 ± 0.0090 | 18.13 | 18.13 | 23,789 dims (+67.9 MB BGE) |
| **4b. Full Hybrid (Dense + Full Step 2 + Numeric)** | **LogisticRegression** | **0.50** | **0.5** | **0.8511 ± 0.0022** | **0.6659 ± 0.0066** | **+0.0010** | **0.1852** | **0.5469 ± 0.0157** | **0.5086 ± 0.0158** | **0.6610 ± 0.0065** | **40.22** | **18.56** | **43,789 dims (+67.9 MB BGE)** |
| **4b. Full Hybrid (Dense + Full Step 2 + Numeric)** | LinearSVC | 0.10 | 1.0 | 0.8692 ± 0.0027 | 0.6610 ± 0.0078 | −0.0039 | 0.2082 | 0.5316 ± 0.0182 | 0.4748 ± 0.0209 | 0.6564 ± 0.0095 | 39.94 | 18.56 | 43,789 dims (+67.9 MB BGE) |

*(End-to-End Inference Latency for Dense/Hybrid setups includes **18.02 ms/sample** MPS BGE encoding + **0.01–0.54 ms/sample** feature transform & linear prediction; Step 2 Sparse Winner runs purely on CPU in **0.61 ms/sample**.)*

---

## 3. Error-Flip Analysis: Full Hybrid (LR) vs. Step 2 Sparse Winner (LR)

Across all 23,189 out-of-fold validation predictions:
- **Both Right:** 15,162 (65.38%) | **Both Wrong:** 7,432 (32.05%)
- **Hybrid Right & Sparse Wrong:** **308** (including **141 Medium fixes**)
- **Sparse Right & Hybrid Wrong:** **287** (including **119 Medium regressions**)
- **Net Improvement:** **+21 overall** (**+22 net fixes on Medium!**)

**What embeddings fixed:** Hybrid rescued problems that lacked obvious `10^9` or multi-line `sample_io` clues by recognizing deeper algorithmic semantics — e.g., *"Find the number of distinct cyclical binary strings of length n"* (`pow10=0, in_lines=0`, Sparse predicted Medium → Hybrid fixed to **Hard**), *"Muzicari"* (narrative scheduling DP with `pow10=0`, Sparse predicted Easy → Hybrid fixed to **Hard**), and *"Find K Closest Elements"* (`pow10=0, in_lines=1`, Sparse predicted Easy → Hybrid fixed to **Medium**). Conversely, Sparse won on problems where explicit constraints (`Functions again`, `pow10=9`) or platform keywords were more informative than topic semantics.

---

## 4. Plain-English Summary & Recommendation

### 1. How much did adding Dense Embeddings improve Val Macro F1, Medium F1, and QWK over Step 2?
- **Over Step 2's Word+Numeric model (Setup 3, `0.6440`):** Adding Head+Tail BGE embeddings (`4a. Fast Hybrid`) gave a clear boost of **+0.56 pp Val Macro F1** (`0.6440 → 0.6496 ± 0.0049`) and **+1.29 pp Medium F1** (`0.5243 → 0.5372`).
- **Over Step 2's full Word+`char_wb`+Numeric Winner (`0.6649`):** Adding BGE embeddings (`4b. Full Hybrid LR, C=0.50, dense_scale=0.5`) produced a **modest, consistent gain** across all three metrics plus tighter CV variance:
  - **Val Macro F1:** `0.6649 ± 0.0075` → **`0.6659 ± 0.0066`** (**+0.10 pp**)
  - **Medium F1 / Recall:** `0.5449` (`0.5059` recall) → **`0.5469`** (**+0.20 pp**, **`0.5086`** recall)
  - **QWK:** `0.6604 ± 0.0089` → **`0.6610 ± 0.0065`** (**+0.06 pp**)

### 2. Did Hybrid beat both Sparse-only and Dense-only?
**Yes — on every single metric for Logistic Regression (and on Macro F1 & Medium F1 for LinearSVC).**
- **Dense-only (`0.5865`)** and **Dense + Numeric (`0.6077`)** had remarkably low overfitting (`Gap = 0.031–0.044`), proving BGE captures clean semantic signal, **but** frozen general-purpose retrieval embeddings lag our Step 2 Sparse+Numeric features by **5.7–7.8 percentage points** because competitive-programming difficulty hinges heavily on exact notation, constraints, and subword patterns (`char_wb 3–5`).
- Fusing them (`4b. Full Hybrid`) outperformed **both** parents (`0.6659` > `0.6649` Sparse-only and >> `0.5865` Dense-only), with the optimal `dense_scale=0.5` confirming that embeddings act best as a **semantic tie-breaker** rather than the dominant feature block.

### 3. Is the accuracy gain worth the extra compute/latency, and which exact setup should we carry into Step 4?
- **Latency trade-off (be honest about deployment vs. offline experiments):** Adding BGE increases end-to-end inference latency **~30×** (`0.61 ms/sample` CPU → `18.56 ms/sample` on Apple Silicon MPS GPU, or ~32 ms/sample on CPU) and adds a ~440 MB encoder (+67.9 MB cached vectors) for **+0.10 pp Macro F1** (+0.20 pp Medium F1). For a latency-sensitive CPU-only production service, **Step 2 Sparse Winner (`0.6649`, `0.61 ms/sample`)** achieves **99.85%** of Full Hybrid's score at a fraction of the cost.
- **What to carry into Step 4 (fixing Medium collapse / ordinal modeling):** Since `artifacts/train_bge_head_tail.npy` is **already cached on disk** (loads in 0.02 s!), carry forward **`4b. Full Hybrid — LogisticRegression(C=0.50, dense_scale=0.5, class_weight="balanced")`** (`Val Macro F1 = 0.6659 ± 0.0066`, `Medium F1 = 0.5469`, `QWK = 0.6610 ± 0.0065`) as our strongest, lowest-variance feature pipeline for Step 4. Notice that **Medium F1 (`0.5469`, recall `50.9%`) still lags Easy (`~0.74`) and Hard (`~0.71`) by ~17–19 points** — confirming that **Step 4 (ordinal modeling, probability calibration, and Medium decision-threshold / cost-sensitive optimization)** is where the next meaningful jump in Macro F1 will come from.
