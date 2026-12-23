# Training-to-Merge Pipeline Activity Diagram & Comparison Report

This report documents and compares the end-to-end training, merging, and evaluation pipelines for our **2 final 3-class difficulty prediction ensembles** (`Easy = 0`, `Medium = 1`, `Hard = 2`):

1. **Ensemble 1 — Logistic Regression Ensemble (`LR + LightGBM`)** *(lighter 1-encoder model)*
2. **Ensemble 2 — Linear SVM Ensemble (`LinearSVC + Companion MLP`)** *(overall winner)*

All feature counts, weights, calibration parameters, cutoffs, and metrics below are verified directly against the repository code, saved model bundles, and evaluation artifacts.

---

## 1. Training-to-Merge Activity Diagram

```mermaid
flowchart LR
    START([Start])
    LOAD["Load TACO<br/>23,189 rows"]
    CLEAN["Data Cleaning and Preprocessing<br/>(dedup, shortcut-free cleaning,<br/>0 train/test overlap)"]
    CV["5-Fold Cross-Validation<br/>(locked seed 42, zero leakage)"]

    START --> LOAD --> CLEAN --> CV

    subgraph TRACK_A["Ensemble 1 — Logistic Regression"]
        A_FEAT["TF-IDF + BGE<br/>21 domain features"]
        A_LR["Logistic regression"]
        A_LGB["LightGBM"]
        A_MERGE["Fixed blend<br/>70% LR + 30% LightGBM<br/>Cutoffs 0.58 / 0.42"]
        A_FEAT --> A_LR --> A_MERGE
        A_FEAT --> A_LGB --> A_MERGE
    end

    subgraph TRACK_B["Ensemble 2 — Linear SVM"]
        B_FEAT["TF-IDF + GTE, Qwen and BGE<br/>(3 encoders)<br/>40 domain features"]
        B_SVM["Linear SVM"]
        B_MLP["Companion MLP"]
        B_MERGE["Calibrated blend (OOF Platt + simplex)<br/>Approx. 30% SVM + 70% MLP<br/>Cutoffs 0.48 / 0.50"]
        B_FEAT --> B_SVM --> B_MERGE
        B_FEAT --> B_MLP --> B_MERGE
    end

    CV --> A_FEAT
    CV --> B_FEAT

    REFIT["Refit each ensemble<br/>on all training rows"]
    A_MERGE --> REFIT
    B_MERGE --> REFIT

    UNLOCK["Unlock taco_test.csv<br/>2,494 rows"]
    TEST["One-Time<br/>Test Evaluation"]
    COMPARE["Compare Model<br/>Performance"]
    BEST["Choose best model"]
    FINAL(["Final prediction<br/>Easy / Medium / Hard"])

    REFIT --> TEST
    UNLOCK --> TEST
    TEST --> COMPARE --> BEST --> FINAL

    classDef shared fill:#eef4ff,stroke:#3b6ea5,color:#111827,stroke-width:1.5px;
    classDef trackA fill:#fff7ed,stroke:#c26d1f,color:#111827,stroke-width:1.5px;
    classDef trackB fill:#ecfdf5,stroke:#15803d,color:#111827,stroke-width:1.5px;
    classDef evalNode fill:#f3e8ff,stroke:#7e22ce,color:#111827,stroke-width:2px;
    classDef lock fill:#fee2e2,stroke:#dc2626,color:#111827,stroke-width:1.5px;
    classDef pick fill:#fef9c3,stroke:#ca8a04,color:#111827,stroke-width:1.5px;
    classDef endpoint fill:#1e3a5f,stroke:#0f172a,color:#ffffff,stroke-width:2px;

    class LOAD,CLEAN,CV,REFIT shared;
    class A_FEAT,A_LR,A_LGB,A_MERGE trackA;
    class B_FEAT,B_SVM,B_MLP,B_MERGE trackB;
    class TEST,COMPARE evalNode;
    class UNLOCK lock;
    class BEST pick;
    class START,FINAL endpoint;
```

---

## 2. Side-by-Side Comparison Table

| Dimension | Ensemble 1 — Logistic Regression Ensemble (`LR + LightGBM`) | Ensemble 2 — Linear SVM Ensemble (`LinearSVC + Companion MLP`, **Winner**) |
| --- | --- | --- |
| **Models / Branches** | **Branch A:** 2-threshold Ordinal `LogisticRegression` (`C=0.50`, unweighted)<br>**Branch B:** 2-threshold Ordinal `LGBMClassifier` (`num_leaves=31`, `max_depth=6`, `lr=0.03`, refit `1,129` / `1,000` trees) | **Branch A:** 2-threshold `CalibratedClassifierCV(LinearSVC(C=0.06, dual=False), cv=3, sigmoid)`<br>**Branch B:** 3-seed TensorFlow/Keras `LowVarOrdinalMLP` (`456 → 192 → 64 → 2`, LayerNormalization, SiLU, Dropout `0.20/0.45/0.45`, label smoothing `0.05`, 33 epochs) |
| **Embedding Models & Total Dim** | **768-d total (1 encoder, L2-norm):**<br>• `BAAI/bge-base-en-v1.5` (`768`-d) | **3,328-d total (3 encoders, all L2-norm):**<br>• `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (`1,536`-d)<br>• `Qwen/Qwen3-Embedding-0.6B` (`1,024`-d)<br>• `BAAI/bge-base-en-v1.5` (`768`-d) |
| **Pooling & Token Budget** | • **BGE-base:** Head `300` + Tail `200` = `500` max content tokens, **CLS pooling** | • **gte-Qwen2-1.5B & Qwen3-0.6B:** Task instruction prompt, Head `768` + Tail `256` = `1,024` max tokens, left-padded **EOS last-token pooling**<br>• **BGE-base:** Head `300` + Tail `200` = `500` max tokens, **CLS pooling** |
| **TF-IDF & Domain Features** | **LR branch (`43,789` feats):**<br>• `43k` TF-IDF (`3k` title word `(1,2)` `min_df=2` + `20k` desc word `(1,2)` `min_df=2` + `20k` raw desc `char_wb (3,5)` `min_df=5`)<br>• `21` scaled domain & `sample_io` features (`median → log1p → StandardScaler`)<br>• `0.5 × BGE-base (768-d)`<br><br>**LightGBM branch (`889` dense feats):**<br>• `768`-d BGE + `21` raw median-imputed numeric + `100`-d `TruncatedSVD(TF-IDF)` | **LinearSVC branch (`22,328` fitted feats; `≤23,368` cap):**<br>• Pruned v2 TF-IDF (`≤20k`, `18,960` fitted: `2k` title word `(1,2)` `min_df=15` [960 fitted] + `10k` desc word `(1,2)` `min_df=15` + `8k` desc `char_wb (3,5)` `min_df=30`)<br>• `40` scaled domain & interaction features (`34` v2 domain + `6` Step 5A interactions)<br>• Weighted embeddings: `1.0 × gte-Qwen2-1.5B` + `0.8 × Qwen3-0.6B` + `0.5 × BGE-base`<br><br>**Companion MLP branch (`456` dense feats):**<br>• PCA & RMS-scaled embeddings: `160`-d `gte-Qwen2-1.5B` (`1.0/rms`) + `128`-d `Qwen3-0.6B` (`1.0/rms`) + `64`-d `BGE-base` (`0.7/rms`)<br>• `64`-d `TruncatedSVD` of full `43k` v2 TF-IDF (`0.7/rms`)<br>• `40` scaled domain features (`StandardScaler × 0.6`) |
| **Merge Rule & Cutoffs** | Fixed probability blend (`0.70 LR + 0.30 LGBM`), monotonicity (`p2 ≤ p1`), cutoffs `(t1=0.58, t2=0.42)` | OOF 1D Platt calibration per branch/threshold → SLSQP Simplex blend (`w1: 0.2860 SVM + 0.7140 MLP`; `w2: 0.2811 SVM + 0.7189 MLP`), monotonicity (`p2 ≤ p1`), cutoffs `(t1=0.50, t2=0.48)` |
| **5-Fold CV (`N = 23,189`)** | Macro F1: `0.6739` *(locked v2 folds; `0.6757` v1 OOF)*<br>Severe ±2 Err: `2.79%` | **Macro F1: `0.6912` ± `0.0108`** \| Medium F1: `0.5766`<br>QWK: `0.7168` \| **Severe ±2 Err: `1.88%`** |
| **Held-Out Test (`N = 2,494`)** | Acc: `0.6636` \| Macro F1: `0.6616` \| Med F1: `0.5730`<br>QWK: `0.6577` \| Severe ±2 Err: `2.33%` | **Acc: `0.6676`** \| **Macro F1: `0.6716`** \| **Med F1: `0.5852`**<br>**QWK: `0.6766`** \| **Severe ±2 Err: `1.40%`** |
| **Bundle Footprint** | `42.24 MB` (`logistic_regression_ensemble.joblib`) + 1 frozen encoder | `27.98 MB` (`preprocessors_and_svm.joblib`, `mlp_seed_42.keras`, `mlp_seed_1042.keras`, `mlp_seed_2042.keras`, `ensemble_config.json`) + 3 frozen encoders |
| **Source Files** | `backend/lr_ensemble_worker.py`, `models/README.md`, `notebooks/11_lightgbm_and_ensembling.ipynb`, `notebooks/12_shortcut_check_and_final_test.ipynb` | `src/v2_stage3_predictor.py`, `scripts/export_v2_stage3_bundle.py`, `models/linear_svm_ensemble/ensemble_config.json`, `scripts/run_v2_opt2_gte15b_cv.py`, `scripts/run_v2_opt2_gte15b_mlp.py`, `scripts/run_v2_opt2_final_test.py` |

### Unified 5-Model Train / Val / Test Summary (`N = 23,189` Train / 5-Fold CV / `N = 2,494` Held-Out Test)

| Model | Train Acc. | Val. Acc. | Test Acc. | Macro-F1 | Gap (Tr, Te) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Hybrid Ordinal LR)* | 0.7843 | 0.6701 | 0.6492 | 0.6481 | 0.1352 |
| **LightGBM** *(Standalone Ordinal LightGBM)* | 0.9838 | 0.6547 | 0.6447 | 0.6467 | 0.3390 |
| **Linear SVM** *(Calibrated Ordinal LinearSVC)* | 0.7588 | 0.6776 | 0.6608 | 0.6614 | 0.0980 |
| **Logistic Regression Ensemble** *(LR + LightGBM)* | 0.8584 | 0.6746 | 0.6636 | 0.6616 | 0.1948 |
| **Linear SVM Ensemble** *(LinearSVC + 3-Seed TensorFlow MLP)* | **0.7648** | **0.6876** | **0.6676** | **0.6716** | **0.0972** |

*\*`Val. Acc.` is 5-fold CV out-of-fold accuracy, `Macro-F1` is held-out Test Macro-F1 on `taco_test.csv` (`N = 2,494`), and `Gap (Tr, Te)` is `Train Acc. − Test Acc.`. Early 12k TF-IDF baselines for comparison: `e3` Logistic Regression (`0.8177 / 0.6460 / 0.6107 / 0.6018 / 0.2071`) and `e4` Linear SVM (`0.8083 / 0.6493 / 0.6195 / 0.6088 / 0.1888`).*

---

## 3. Step-by-Step Pipeline Report

### Overview

We frame competitive programming difficulty prediction as a **3-class ordered classification task** (`Easy = 0`, `Medium = 1`, `Hard = 2`) over problem titles, statements, and sample I/O pairs from the TACO dataset (`23,189` training problems, `2,494` held-out test problems). Rather than predicting independent nominal classes—which frequently causes Medium collapse and severe Easy↔Hard (±2) mistakes—both final pipelines use **Frank & Hall 2-threshold cumulative ordinal modeling**, predicting $p_1 = P(y \ge \text{Medium})$ and $p_2 = P(y \ge \text{Hard})$. After systematic ablations across sparse linear baselines, gradient boosted trees, neural networks, and multi-encoder representations, we distilled everything down to **two complementary final ensembles**: the **Logistic Regression Ensemble (`LR + LightGBM`)** as a fast, single-encoder benchmark, and the **Linear SVM Ensemble (`LinearSVC + Companion MLP`)** as our **overall winner**—achieving the highest 5-Fold CV Macro F1 (`0.6912` vs. `0.6739`), highest Held-Out Test Macro F1 (`0.6716` vs. `0.6616`), strongest Medium F1 (`0.5852` vs. `0.5730`), highest QWK (`0.6766` vs. `0.6577`), and cutting severe ±2 Easy↔Hard errors by ~40% (`1.40%` vs. `2.33%`).

### Pipeline Stages

1. **Data Preparation & Leakage Guardrails (`src/v2_cv_harness.py`):**
   - Load `taco_clean_combined.csv` and merge raw difficulty tiers into 3 ordered classes (`easy → 0`; `medium`, `medium_hard → 1`; `hard`, `very_hard → 2`).
   - Filter out overly short entries (`<20` description chars or `<2` title chars), drop conflicting-label duplicates, and deduplicate by normalized description (`23,189` training rows: `7,243` Easy, `8,000` Medium, `7,946` Hard).
   - Keep `data/processed/taco_test.csv` (`2,494` rows: `500` Easy, `1,000` Medium, `994` Hard) strictly locked with **0 overlapping normalized descriptions** against training, and lock deterministic **5-Fold Stratified CV** splits (`artifacts/v2_cv_folds.npy`, `seed=42`). Every vectorizer, imputer, scaler, PCA, SVD, calibrator, weight, and cutoff is fit strictly inside training folds.

2. **Feature & Embedding Extraction (`src/v2_features.py`, `backend/model_service.py`):**
   - **Ensemble 1 (`LR + LightGBM`):** Applies E1 cleaning (`clean_text_field`) for word TF-IDF and `BAAI/bge-base-en-v1.5` (`768`-d, Head `300` + Tail `200` tokens, CLS pooling, L2-norm), keeps raw text for `char_wb (3,5)` and extracts **21 domain/`sample_io` features** (lengths, `max_power_of_10`, modulo flags, math symbols, and I/O stats).
   - **Ensemble 2 (`LinearSVC + Companion MLP`):** Applies v2 shortcut-free cleaning (`clean_text_for_tfidf`, stripping Markdown fences/backticks and platform dividers while preserving math exponents), expands tabular cues to **40 non-collinear domain & interaction features** (34 v2 domain features including modulo-free `max_constraint_log10`, constraint buckets, algorithmic concept counts, and I/O flags + 6 Step 5A interactions), and extracts **3 L2-normalized dense embeddings (`3,328`-d total)**: instruction-prompted `gte-Qwen2-1.5B-instruct` (`1,536`-d) and `Qwen3-Embedding-0.6B` (`1,024`-d) with Head `768` + Tail `256` EOS pooling, plus `BGE-base` (`768`-d) Head `300` + Tail `200` CLS pooling.

3. **Branch Training (`LR + LightGBM` vs. `LinearSVC + Companion MLP`):**
   - **Track A (`LR + LightGBM`):** Fits two binary `LogisticRegression(C=0.50)` models on `43,789` hybrid sparse+dense features (`43k` TF-IDF + `21` scaled numeric + `0.5×` BGE) and two regularized binary `LGBMClassifier` models on `889` dense features (`768` BGE + `21` raw numeric + `100` SVD). On full-train refit, LightGBM uses `1.15×` CV median early-stopping trees (`1,129` for `M1`, `1,000` for `M2`).
   - **Track B (`LinearSVC + Companion MLP`):** Fits two sigmoid-calibrated `LinearSVC(C=0.06, cv=3)` models on `22,328` sparse+dense features (pruned `≤20k` TF-IDF + `40` scaled domain + weighted `1.0× gte + 0.8× Qwen3 + 0.5× BGE`) alongside a 3-seed TensorFlow/Keras `LowVarOrdinalMLP` (`seeds = [42, 1042, 2042]`, `456 → 192 → 64 → 2`, label smoothing `0.05`, `AdamW`, 33 epochs) on `456` RMS-scaled dense features (PCA embeddings `160 + 128 + 64` + `64` SVD + `40` scaled domain). During 5-fold CV, a third Extra-Trees LightGBM branch was also tested, but the simplex optimizer assigned it `0.0` weight, allowing the final winner bundle to drop LightGBM completely.

4. **Ensemble Merging:**
   - Each track combines its two complementary branches (sparse linear + nonlinear dense) into monotonic cumulative probabilities $(p_1, p_2)$ and applies its locked ordinal thresholds (detailed in **Merge Rules** below).

5. **One-Time Held-Out Test Evaluation (`results/step6_final_test_results.json`, `results/v2_opt2_final_test_results.json`):**
   - Both locked pipelines are refit on 100% of the `23,189` training rows with zero test-time tuning and evaluated once on `taco_test.csv` (`N = 2,494`). Both ensembles beat early TF-IDF baselines (`e4` LinearSVC: `0.6088` Test Macro F1, `5.61%` severe errors), with the **Linear SVM Ensemble** winning on overall Macro F1 (`0.6716`), Medium F1 (`0.5852`), QWK (`0.6766`), and severe error rate (`1.40%`).

---

### Exact Merge Rules (Verified in Code)

#### Track A — Logistic Regression Ensemble (`backend/lr_ensemble_worker.py`)
1. **Weighted Cumulative Blend (No Post-Hoc Calibration):** Combine the raw binary probabilities from `lr_m1/lr_m2` and `lgb_m1/lgb_m2` using locked weights `w_lr = 0.70` and `w_lgbm = 0.30`:
   $$p_1 = 0.70\,p_{1,\text{LR}} + 0.30\,p_{1,\text{LGBM}}, \qquad p_2 = 0.70\,p_{2,\text{LR}} + 0.30\,p_{2,\text{LGBM}}$$
2. **Monotonicity Projection (`enforce_ordinal_monotonicity`):** Clip $(p_1, p_2)$ to $[0, 1]$; whenever $p_2 > p_1$, replace both with their midpoint $0.5(p_1 + p_2)$ so $0 \le p_2 \le p_1 \le 1$.
3. **Locked Threshold Decision (`t1 = 0.58`, `t2 = 0.42`):** Predict **Hard (`2`)** if $p_2 \ge 0.42$, else **Medium (`1`)** if $p_1 \ge 0.58$, else **Easy (`0`)**.
4. **3-Class Probabilities (`combine_ordinal_probas`):** Compute $[1 - p_1,\; \max(0, p_1 - p_2),\; p_2]$ and renormalize to sum to `1`.

#### Track B — Linear SVM Ensemble (`src/v2_stage3_predictor.py`, `models/linear_svm_ensemble/ensemble_config.json`)
1. **Base Branch Outputs:** Average sigmoid probabilities across the 3 MLP seeds (`seeds = 42, 1042, 2042`) and take `CalibratedClassifierCV` probabilities from `svm1/svm2`, enforcing monotonicity (`p2 ≤ p1`) on each branch individually.
2. **Locked OOF 1D Platt Calibration:** Map each branch's cumulative probabilities through logit-space Platt parameters fit strictly on 5-fold training OOFs (L-BFGS-B minimizing binary log-loss, with probabilities clipped to $[10^{-6}, 1 - 10^{-6}]$), followed by per-branch monotonicity enforcement:
   - **LinearSVC:** $c_{1,\text{SVM}} = \sigma(1.0722\,\text{logit}(p_{1,\text{SVM}}) - 0.0380)$, $\;c_{2,\text{SVM}} = \sigma(1.0674\,\text{logit}(p_{2,\text{SVM}}) + 0.0270)$
   - **Companion MLP:** $c_{1,\text{MLP}} = \sigma(1.0346\,\text{logit}(p_{1,\text{MLP}}) + 0.0885)$, $\;c_{2,\text{MLP}} = \sigma(1.0203\,\text{logit}(p_{2,\text{MLP}}) - 0.1117)$
3. **Per-Threshold Non-Negative Simplex Blend:** Blend calibrated branch probabilities using SLSQP log-loss-optimal convex weights (sum to `1`, fit strictly on calibrated training OOFs; candidate LightGBM branch received `0.0` weight and was excluded):
   $$p_{1,\text{ens}} = 0.286002\,c_{1,\text{SVM}} + 0.713998\,c_{1,\text{MLP}}$$
   $$p_{2,\text{ens}} = 0.281103\,c_{2,\text{SVM}} + 0.718897\,c_{2,\text{MLP}}$$
4. **Monotonicity Projection & Locked Cutoffs (`t1 = 0.50`, `t2 = 0.48`):** Apply `enforce_ordinal_monotonicity(p1_ens, p2_ens)`, then predict **Hard (`2`)** if $p_{2,\text{ens}} \ge 0.48$, else **Medium (`1`)** if $p_{1,\text{ens}} \ge 0.50$, else **Easy (`0`)**. Convert $(p_{1,\text{ens}}, p_{2,\text{ens}})$ to 3-class probabilities via `combine_ordinal_probas`.
