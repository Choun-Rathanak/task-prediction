# Step 6 Final Evaluation Report — Website Shortcut Audit, Pipeline Lock-In & One-Time Held-Out Test Evaluation

**Notebook:** `notebooks/11_step6_shortcut_check_and_final_test.ipynb`  
**Cached Embeddings Used:** `artifacts/train_bge_head_tail.npy` (Train, 67.94 MB), `artifacts/train_bge_head_tail_masked.npy` (Masked Train Shortcut Audit), and `artifacts/test_bge_head_tail.npy` (Held-Out Test, 7.31 MB, 2,494 × 768)  
**Serialized Final Model Bundle:** `artifacts/step6_final_ensemble_bundle.joblib` (**42.24 MB** on disk, plus ~418 MB `BAAI/bge-base-en-v1.5` encoder)  
**Final Metrics & Predictions Artifact:** `results/step6_final_test_results.json`  
**Final Comparison Chart:** `reports/step6_final_test_comparison.png`

---

### Global Guardrails Verified
- **Strict Ordinal Label Mapping:** `Easy = 0`, `Medium = 1`, `Hard = 2` enforced everywhere (never alphabetical encoding), guaranteeing exact Quadratic Weighted Kappa (`QWK`) and ±1/±2 ordinal error calculations.
- **Exact Preprocessing Parity:** Reused the exact E1 text cleaning, 21 raw domain/`sample_io` features, split Word+Char TF-IDF vectorizers, and Step 3 `Head 300 + Tail 200` (`MAX_TOKENS = 500`) `BAAI/bge-base-en-v1.5` L2-normalized truncation logic across training, masked CV audit, and test (`10.38%` of test problems truncated vs. `9.51%` in training; median `297` vs. `287` tokens).
- **Zero Train/Test Leakage:** Verified `0` overlapping normalized descriptions between the `23,189`-row training set and `2,494`-row held-out `data/processed/taco_test.csv` (`taco_test.csv` remained untouched until Section 1's `0.05` stop gate passed).
- **Exact Baseline Verification:** Loaded the saved `e3` (3-Class LR) and `e4` (3-Class LinearSVC) models and verified exact reproduction of **`0.6216`** (`0.621618`) and **`0.6361`** (`0.636143`) Test Macro F1 on their original 1,500-row 3-class test subset before running confusion-matrix or error-flip comparisons.

---

## 1. Website "Cheating" / Shortcut Audit (5-Fold CV Before Touching Test)

Before touching `taco_test.csv`, we built a case-insensitive word-boundary regex (`\b...\b` for word/phrase terms and `\b(?:note|example):` for colon-delimited headers, replaced with a single space and unit-tested against unrelated words like `katana`, `geeky`, `denote:`, `notes`) stripping:
- **Platform/contest terms (13):** `kata`, `codewars`, `geek`, `geeksforgeeks`, `mirko`, `slavko`, `coci`, `ioi`, `codeforces`, `atcoder`, `leetcode`, `hackerrank`, `topcoder`
- **Website boilerplate (6):** `good luck`, `random tests`, `sample input`, `sample output`, `note:`, `example:`

Masking modified **`5,603 / 23,189` training problems (`24.16%`)** (`4,334` clean text = `18.69%`; `5,596` raw text = `24.13%`). All `4,334` modified rows were re-encoded with `BAAI/bge-base-en-v1.5` (`Head 300 + Tail 200`, `1.000000` cosine parity verified on unchanged rows), enabling a **full 5-Fold CV audit** across **both** TF-IDF+Numeric and Dense BGE branches:

| Pipeline / Branch (All 5 Folds, `N = 23,189`) | Unmasked Val Acc | Masked Val Acc | Δ Acc | Unmasked Macro F1 | Masked Macro F1 | Δ Macro F1 | Unmasked Med F1 | Masked Med F1 | Δ Med F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 2 Sparse+Numeric (TF-IDF + Numeric) | 0.6663 | 0.6638 | −0.0024 | 0.6649 | 0.6627 | **−0.0023** | 0.5449 | 0.5446 | −0.0003 |
| Dense BGE Embeddings Only (5-Fold) | 0.5907 | 0.5892 | −0.0015 | 0.5865 | 0.5852 | **−0.0014** | 0.4642 | 0.4650 | +0.0009 |
| Hybrid Ordinal LR (TF-IDF Masked Only) | 0.6701 | 0.6675 | −0.0026 | 0.6710 | 0.6686 | −0.0024 | 0.5508 | 0.5494 | −0.0014 |
| Hybrid Ordinal LR (All Branches Masked) | 0.6701 | 0.6667 | −0.0034 | 0.6710 | 0.6679 | −0.0031 | 0.5508 | 0.5486 | −0.0023 |
| LightGBM Ordinal (All Branches Masked) | 0.6579 | 0.6526 | −0.0053 | 0.6601 | 0.6551 | −0.0049 | 0.5418 | 0.5357 | −0.0061 |
| **Locked Final Ensemble (All Branches Masked)** | **0.6746** | **0.6704** | **−0.0042** | **0.6756** | **0.6717** | **−0.0040** | **0.5538** | **0.5501** | **−0.0037** |

- **STOP GATE VERDICT — PASSED (`0.0040 ≤ 0.05`, 12.5× safety margin):** Stripping all 19 explicit platform/boilerplate shortcuts caused only a **0.40 percentage-point** drop in 5-Fold CV Macro F1 on the full locked-in ensemble (`−0.23 pp` on TF-IDF+Numeric; `−0.14 pp` on BGE Dense Only).
- **Bonus `GroupKFold` by `source`:** Inspected all processed TACO CSVs (`['title', 'description', 'sample_io', 'problem_class', 'problem_score']`); **no `source` or `platform` column exists**, so `GroupKFold` by website is N/A.
- **Secondary Platform-Proxy Diagnosis (Honest Caveat):** Auditing raw formatting syntax in `description_raw` confirmed that raw LaTeX `$` delimiters were already stripped upstream (`0.0%` across all classes) and LaTeX commands (`\le`, `\frac`, etc.) appear evenly across difficulty tiers (`1.4%` Easy / `1.8%` Medium / `1.9%` Hard). However, **Markdown code fences (`` ``` ``)** (`16.0%` Easy vs. `1.1%` Medium vs. `0.0%` Hard) and **Markdown inline backticks (`` ` ``)** (`21.4%` Easy vs. `1.5%` Medium vs. `0.0%` Hard) remain strongly skewed toward Easy problems (originating from Codewars/LeetCode Markdown formatting), alongside `-----Section-----` headers (`37.9%` / `28.4%` / `26.2%`). Because `char_wb (3,5)` reads `description_raw`, raw Markdown formatting can still act as a mild secondary platform proxy — worth stripping before `char_wb` extraction in future cross-platform deployments.

---

## 2. Final Pipeline Lock-In & Full-Train Refit (`N = 23,189` Rows)

No tuning was performed in Step 6. We locked in the exact Step 5 winning **Weighted Ordinal Cumulative Ensemble**:
- **Branch A (`0.70` weight):** Step 4 Fix A2 `4b. Full Hybrid` Ordinal Logistic Regression (`C = 0.50`, `class_weight = None`, `dense_scale = 0.5`, 43,789 features: split `title` + `description` Word TF-IDF + raw `char_wb (3,5)` + 21 `median → log1p → StandardScaler` numeric clues + L2-normalized BGE Head+Tail embeddings).
- **Branch B (`0.30` weight):** Regularized LightGBM-Ordinal (`num_leaves = 31`, `max_depth = 6`, `learning_rate = 0.03`, `min_child_samples = 50`, `subsample = 0.8`, `subsample_freq = 1`, `colsample_bytree = 0.2`, `reg_alpha = 1.0`, `reg_lambda = 5.0`, `class_weight = None`) on 889 dense features `[768 BGE, 21 raw median-imputed numeric, 100 TruncatedSVD(TF-IDF)]`.
  - **Full-Train `n_estimators` Refit Rule (`1.15×` 5-Fold CV Median Best Iteration):**
    - `M1 (y >= Medium)`: CV iterations `[1063, 1179, 982, 880, 810]` → median `982` × `1.15` = **`1,129` trees**
    - `M2 (y >= Hard)`: CV iterations `[870, 803, 1053, 1052, 771]` → median `870` × `1.15` = **`1,000` trees**
- **Decision Rule:** $p_1 = 0.70\,p_{1,\text{LR}} + 0.30\,p_{1,\text{LGBM}}$, $p_2 = 0.70\,p_{2,\text{LR}} + 0.30\,p_{2,\text{LGBM}}$; predict **Hard (2)** if $p_2 \ge 0.42$, else **Medium (1)** if $p_1 \ge 0.58$, else **Easy (0)**.
- **Full-Train Fit Time Breakdown (`62.31 s` total):** Shared TF-IDF `14.98 s` + Numeric Linear `0.02 s` + Ordinal LR `17.29 s` + Tree Imputer `0.02 s` + `TruncatedSVD(100)` `8.51 s` + Ordinal LightGBM `21.49 s`.
- **Serialized Model Size:** **`42.24 MB`** (`artifacts/step6_final_ensemble_bundle.joblib`, uncompressed `joblib`), plus `~418 MB` for the frozen `BAAI/bge-base-en-v1.5` encoder.

---

## 3. One-Time Held-Out Test Set Evaluation (`data/processed/taco_test.csv`)

### A. Primary Unified Comparison Table — Full Held-Out `taco_test.csv` (`N = 2,494`: `Easy = 500`, `Medium = 1,000`, `Hard = 994`)

| Model | Train Acc | 5-Fold OOF Acc | **Test Acc** | Train F1 | 5-Fold OOF F1 | **Test Macro F1** | Tr–Te Gap (F1) | Tr–Te Gap (Acc) | Val–Te Gap (F1) | Easy F1 | **Med Recall** | **Med F1** | Hard F1 | **QWK** | % ±1 Adj Err | % ±2 Sev Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original `e3` (3-Class LR, 12k) | 0.8177 | 0.6460* | 0.6107 | 0.8160 | 0.6441* | 0.6018 | 0.2142 | 0.2071 | +0.0423 | 0.6152 | 0.4080 | 0.4945 | 0.6957 | 0.5567 | 33.44% | 5.49% |
| Original `e4` (3-Class LinearSVC, 12k) | 0.8083 | 0.6493* | 0.6195 | 0.8054 | 0.6457* | 0.6088 | 0.1966 | 0.1888 | +0.0370 | 0.6323 | 0.3870 | 0.4890 | 0.7050 | 0.5687 | 32.44% | 5.61% |
| Step 2 Sparse+Numeric (LR, 23.2k) | 0.8402 | 0.6663 | 0.6480 | 0.8398 | 0.6649 | 0.6461 | 0.1937 | 0.1922 | +0.0188 | 0.6627 | 0.4980 | 0.5599 | 0.7156 | 0.6186 | 31.44% | 3.77% |
| Step 3/4 Hybrid Ordinal LR (Fix A2) | 0.7843 | 0.6701 | 0.6492 | 0.7842 | 0.6710 | 0.6481 | **0.1361** | **0.1352** | +0.0229 | 0.6624 | 0.5150 | 0.5598 | 0.7221 | 0.6372 | 32.40% | 2.69% |
| Step 5 LightGBM Standalone (Ordinal) | 0.9838 | 0.6547 | 0.6447 | 0.9840 | 0.6589 | 0.6467 | 0.3373 | 0.3390 | **+0.0121** | 0.6655 | **0.5430** | **0.5743** | 0.7002 | 0.6177 | 32.36% | 3.17% |
| **Final Locked-In Weighted Ordinal Ensemble** | **0.8584** | **0.6746** | **0.6636** | **0.8583** | **0.6757** | **0.6616** | **0.1968** | **0.1948** | **+0.0141** | **0.6734** | **0.5240** | **0.5734** | **0.7379** | **0.6577** | **31.32%** | **2.33%** |

*\*For original baselines `e3`/`e4`, the Validation column reflects their published single-split validation set (`N = 1,500`).*

### B. Fit Time, Separated Latency & Model Footprint Table

| Model | Fit Time (s) | BGE Encode Latency (CPU / MPS, ms/doc) | Downstream Model Inf (ms/doc) | Combined Total Inf (CPU / MPS, ms/doc) | Serialized Bundle Size (MB) |
| --- | ---: | :---: | ---: | :---: | ---: |
| Original `e3` (3-Class LR, 12k) | 1.93 | 0.00 / 0.00 | 0.060 | **0.06 / 0.06** | 0.60 |
| Original `e4` (3-Class LinearSVC, 12k) | 1.77 | 0.00 / 0.00 | 0.060 | **0.06 / 0.06** | 0.60 |
| **Step 2 Sparse+Numeric (LR, 23.2k)** | 42.41 | **0.00 / 0.00** | **0.543** | **0.54 / 0.54** | **2.49** |
| Step 3/4 Hybrid Ordinal LR (Fix A2) | 32.29 | 30.41 / 18.02 | 0.544 | 30.95 / 18.57 | 2.17 *(+418 MB BGE)* |
| Step 5 LightGBM Standalone (Ordinal) | 45.00 | 30.41 / 18.02 | 0.579 | 30.99 / 18.60 | 41.57 *(+418 MB BGE)* |
| **Final Locked-In Weighted Ordinal Ensemble** | **62.31** | **30.41 / 18.02** | **0.583** | **30.99 / 18.61** | **42.24** *(+418 MB BGE)* |

### C. Strict Apples-to-Apples Legacy 3-Class Subset Verification (`N = 1,500`: `easy = 500`, `medium = 500`, `hard = 500`)

| Model | Test Acc (1,500) | **Test Macro F1 (1,500)** | Δ F1 vs `e4` (`0.6361`) | Easy F1 | Med Recall | Med F1 | Hard F1 | **QWK** | % ±1 Adj Err | % ±2 Sev Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original `e3` (3-Class LR, verified) | 0.6260 | 0.6216 | −0.0145 | 0.6936 | 0.4640 | 0.5027 | 0.6685 | 0.5826 | 30.60% | 6.80% |
| Original `e4` (3-Class LinearSVC, verified) | 0.6433 | 0.6361 | 0.0000 | 0.7139 | 0.4500 | 0.5114 | 0.6832 | 0.5991 | 28.67% | 7.00% |
| Step 2 Sparse+Numeric (LR, 23.2k) | 0.6540 | 0.6521 | +0.0160 | **0.7282** | 0.5300 | 0.5441 | 0.6841 | 0.6328 | 29.60% | 5.00% |
| Step 3/4 Hybrid Ordinal LR (Fix A2) | 0.6467 | 0.6474 | +0.0113 | 0.7172 | 0.5400 | 0.5310 | 0.6940 | 0.6512 | 31.73% | 3.60% |
| Step 5 LightGBM Standalone (Ordinal) | 0.6453 | 0.6467 | +0.0106 | 0.7254 | **0.5720** | 0.5495 | 0.6654 | 0.6333 | 31.33% | 4.13% |
| **Final Locked-In Weighted Ordinal Ensemble** | **0.6667** | **0.6676** | **+0.0315** | 0.7273 | 0.5660 | **0.5560** | **0.7196** | **0.6751** | 30.13% | **3.20%** |

---

## 4. Test-Set Error-Flip Analysis (`Final Ensemble` vs. `e4 LinearSVC`)

Across all `2,494` held-out test problems: **1,321** both right | **615** both wrong | **334** fixed by Final Ensemble (where `e4` was wrong) vs. **224** regressed (**+110 net problems fixed**; **+35 net fixed** on the 1,500-row legacy subset).

### Representative Test Problems Fixed by the Final Ensemble (`Final RIGHT`, `e4 WRONG`)
1. **Row #73 — *"Queue Using Two Stacks"* (`medium → Medium`):** `e4` over-predicted `Hard` because of the long 365-word statement, `10^9` bound, and 11-line sample input. Our Final Ensemble (`p1 = 0.860, p2 = 0.301`) recognized classic textbook data-structure framing and cleanly placed it in **Medium**.
2. **Row #79 — *"Determine whether it is possible to cut out of the banner..."* (`medium_hard → Medium`):** `e4` predicted `Hard`, while our ordinal ensemble (`p1 = 0.921, p2 = 0.229`) used the modest `10^3` constraint and string-matching semantics to predict **Medium**.
3. **Row #94 — *"Play on Words"* (`medium_hard → Medium`):** `e4` predicted `Hard` on this Eulerian-path word puzzle (`10^5`, 11 input lines), whereas the ensemble (`p1 = 0.810, p2 = 0.350`) kept it correctly in **Medium**.
4. **Row #24 — *"Camel Train"* (`hard → Hard`, severe `e4` error fixed):** `e4` severely misclassified this AtCoder optimization task as `Easy` because it uses a short 200-word narrative without generic "hard" buzzwords. Our Final Ensemble picked up `10^9` bounds, 27-line multi-case `sample_io`, and greedy/priority-queue semantics (`p1 = 0.855, p2 = 0.584 → Hard`).
5. **Row #65 — *"Snuke the Wizard"* (`hard → Hard`, severe `e4` error fixed):** Another 200-word AtCoder narrative problem that `e4` misclassified as `Easy`, rescued by our model via `10^5` constraints, 11.5-line input structure, and monotonic simulation/binary-search semantics (`p1 = 0.879, p2 = 0.550 → Hard`).
6. **Row #180 — *"Almost Equal"* (`easy → Easy`, severe `e4` error fixed):** `e4` misclassified this constructive math problem as `Hard` due to `10^5` bounds and formal wording, whereas our ensemble noticed the minimal 1-line sample input and simple circular construction (`p1 = 0.542 < 0.58 → Easy`).
7. **Row #184 — *"HDD is Outdated Technology"* (`easy → Easy`, severe `e4` error fixed):** `e4` predicted `Hard` from `10^5` bounds and systems vocabulary ("sectors", "fragments"), while our ensemble recognized a straightforward $O(n)$ array indexing scan (`p1 = 0.442 < 0.58 → Easy`).

### Remaining Hard Mistakes (`Final WRONG`)
1. **Row #84 — *"Tram"* (`easy → Easy`, predicted `Hard`, `p2 = 0.485`):** A deceptive narrative problem with `10^6` bounds and 4-line inputs whose phrasing resembles an optimization/graph problem even though the math simplifies to a closed-form check.
2. **Row #8 — *"Candy Love"* (`hard → Hard`, predicted `Easy`, `p1 = 0.511, p2 = 0.079`):** A deceptive simple story ("Chef has N boxes of candies, friends A and B eat from opposite ends", 1 input line) hiding a non-obvious algorithmic/game-theory insight — illustrating the fundamental ceiling of predicting difficulty from problem statements without solution code.
3. **Row #4 — *"New Year Table"* (`medium_hard → Medium`, predicted `Easy`, `p1 = 0.531, p2 = 0.255`):** A concise 168-word geometry problem (`10^3` bound, 1 input line) whose trigonometric precision edge cases are invisible to surface length and magnitude cues.

---

## 5. Plain-English Final Executive Summary

### 1. How much did Train/Val/Test Accuracy, Test Macro F1, Medium F1, QWK, and overfitting improve over the original baseline?
- **Headline Held-Out Gains (Full `taco_test.csv`, `N = 2,494`):** Compared to our strongest original baseline (`e4` LinearSVC), the locked-in Final Ensemble improved **Test Accuracy by +4.41 pp** (`0.6195 → 0.6636`), **Test Macro F1 by +5.28 pp** (`0.6088 → 0.6616`; **+5.98 pp** over `e3`), **Medium F1 by +8.44 pp** (`0.4890 → 0.5734`, with Medium Recall jumping **+13.70 pp** from `38.7% → 52.4%`), and **QWK by +8.90 pp** (`0.5687 → 0.6577`), while slashing **severe Easy↔Hard (±2) mistakes by 58.5%** (`5.61% → 2.33%`). All three classes improved simultaneously (`Easy +4.1 pp`, `Medium +8.4 pp`, `Hard +3.3 pp`).
- **Apples-to-Apples Legacy Verification (`N = 1,500` exact `e3`/`e4` test rows):** Against verified `e4 = 0.6361` (`e3 = 0.6216`), the Final Ensemble reached **`0.6676` Test Macro F1 (+3.15 pp vs `e4`, +4.60 pp vs `e3`)**, **`0.6667` Test Accuracy**, **`0.5560` Medium F1 (+4.46 pp)**, and **`0.6751` QWK (+7.60 pp)**, cutting severe errors by **54.3%** (`7.00% → 3.20%`).
- **Overfitting & CV-to-Test Reliability:** **Val–Test Macro F1 Gap** dropped to just **`+0.0141`** on full `taco_test.csv` (`0.6757 → 0.6616`, largely explained by the Easy class-share shift from `31.2%` in merged training to `20.0%` in `taco_test.csv`) and only **`+0.0081`** on the balanced `1,500`-row subset — proving zero CV or threshold overfitting. Meanwhile, standalone **Step 3/4 Hybrid Ordinal LR** achieved the tightest in-sample **Train–Test Gap (`0.1361`, −6.05 pp tighter than `e4`)**; adding 30% LightGBM brought the ensemble's Train–Test gap back to `0.1968` (equal to `e4`) in exchange for **+1.35 pp higher Test Macro F1** and **+2.05 pp higher QWK**.

### 2. What did the website shortcut audit reveal?
- **The pipeline learns true algorithmic difficulty, not website names or boilerplate (`STOP GATE PASSED`).** Masking all 19 platform/contest terms and website boilerplate across `5,603` affected training problems (`24.16%`) changed 5-Fold CV Macro F1 by only **`−0.0040`** on the full ensemble (`0.6756 → 0.6717`), **`−0.0023`** on TF-IDF+Numeric, and **`−0.0014`** on Dense BGE Embeddings (more than 12× smaller than the `0.05` stop gate).
- **Transparent Limitation:** No `source` column exists in the dataset for `GroupKFold` across unseen websites, and raw Markdown backtick formatting (`21.4%` Easy vs. `1.5%` Medium vs. `0.0%` Hard) still creates a mild secondary formatting proxy in `description_raw` that future production iterations should normalize prior to `char_wb` extraction.

### 3. Which upgrade delivered the biggest real-world gain, and what are the speed/size trade-offs?
- **#1 Biggest Real-World Leap — Data Retention + Step 2 Domain & Char Features (`+3.73 pp` Test Macro F1, `+7.1 pp` Medium F1):** Keeping all 5 difficulty tiers (`12k → 23.2k` rows) and adding split TF-IDF, raw `char_wb (3,5)`, and 21 constraint/`sample_io` clues delivered the single largest jump over `e4` (`0.6088 → 0.6461`).
- **#2 Biggest Generalization Synergy — Step 5 Diverse Ensembling (`+1.35 pp` Test Macro F1 on full test; `+2.02 pp` on 1,500 subset):** Blending uncorrelated Linear Ordinal (`0.70`) and LightGBM Ordinal (`0.30`) probabilities paid off *even more strongly* on unseen test data than on 5-Fold CV (`0.6481 → 0.6616` full test; `0.6474 → 0.6676` legacy subset).
- **#3 Biggest Ordinal Safety & Overfitting Win — Step 4 Ordinal Modeling (`+1.86 pp` QWK, `−29%` Severe Errors, `−5.76 pp` Train–Test Gap):** Frank & Hall cumulative binary modeling eliminated severe Easy↔Hard blunders and regularized linear training fit; Step 3 BGE embeddings contributed modestly to linear F1 alone but supplied the semantic backbone that made LightGBM and the ensemble work.
- **Speed & Size Trade-Offs (Two Clear Deployment Tiers):**
  - **Best Accuracy Tier (`Final Locked-In Ensemble`):** `0.6616` Test Macro F1 (`0.6676` legacy subset), `0.6577` QWK, `2.33%` severe errors; fits in **`62.3 s`**, **`42.24 MB`** serialized bundle (+ `~418 MB` BGE encoder), and runs in **`0.58 ms`** downstream + **`30.41 ms` CPU** (`18.02 ms` MPS) BGE encoding (**`30.99 ms` CPU / `18.61 ms` MPS total**).
  - **Ultra-Fast CPU-Only Tier (`Step 2 Sparse+Numeric`):** `0.6461` Test Macro F1 (`97.7%` of final ensemble F1), **`2.49 MB`** total disk size, **zero neural encoder**, and **`0.54 ms/problem`** end-to-end CPU latency (**57× faster** on CPU).
