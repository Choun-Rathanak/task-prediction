# How We Train and Combine Our Models (Simple Guide)

Goal: read a programming problem and predict **Easy / Medium / Hard**.

We build **two ensembles**. An ensemble is a team of models whose answers are mixed into one answer.

| | Ensemble 1 | Ensemble 2 (winner) |
| --- | --- | --- |
| Team | Logistic Regression + LightGBM | Linear SVM + Companion MLP |
| Text encoders | 1 (BGE) | 3 (GTE-Qwen2, Qwen3, BGE) |
| Domain features | 21 | 40 |
| Blend | fixed 70% / 30% | calibrated, about 29% / 71% |
| 5-fold CV Macro F1 | 0.6739 | **0.6912** |
| Test Macro F1 | 0.6616 | **0.6716** |

---

## 1. Big picture

```mermaid
flowchart LR
    START([Start]) --> DATA["Load TACO<br/>23,189 rows"]
    DATA --> CLEAN["Clean text<br/>+ remove duplicates"]
    CLEAN --> FEATS["Make features<br/>(TF-IDF, embeddings, domain)"]
    FEATS --> CV["5-fold CV<br/>(train and check)"]
    CV --> E1["Ensemble 1<br/>LR + LightGBM"]
    CV --> E2["Ensemble 2<br/>SVM + MLP"]
    E1 --> REFIT["Refit on all<br/>23,189 rows"]
    E2 --> REFIT
    REFIT --> TEST["One test on<br/>taco_test.csv (2,494 rows)"]
    TEST --> PICK["Pick best"] --> OUT(["Easy / Medium / Hard"])
```

---

## 2. The ideas you need first

### 2.1 Three kinds of input features
1. **TF-IDF**: counts of words and letter pieces. Rare, meaningful words get a higher score.
2. **Embeddings**: a pretrained language model turns the problem text into a list of numbers that carries its meaning. The models are frozen, so we do not train them.
3. **Domain features**: numbers we compute by hand, such as how big the constraints are, whether there is `mod 10^9+7`, and how many math symbols appear. (21 in Ensemble 1, 40 in Ensemble 2.)

### 2.2 "Ordinal" trick: Easy < Medium < Hard
The labels have an order, so we do not ask "which of 3 classes?". We ask two yes/no questions instead (this is the Frank & Hall method):

- **p1** = chance the problem is **harder than Easy** (Medium or Hard)
- **p2** = chance the problem is **Hard**

```mermaid
flowchart TD
    P["Model gives p1 and p2"] --> Q1{"p2 ≥ t2 ?"}
    Q1 -- yes --> HARD([Hard])
    Q1 -- no --> Q2{"p1 ≥ t1 ?"}
    Q2 -- yes --> MED([Medium])
    Q2 -- no --> EASY([Easy])
```

So every model is really **two small models** (one for p1, one for p2). `t1` and `t2` are the **cutoffs**. We tune them on out-of-fold predictions, never on the test set.

A rule is applied so that `p2 ≤ p1`. A problem cannot be more likely Hard than "harder than Easy".

### 2.3 Cross-validation (5-fold)
Split the 23,189 training rows into 5 parts. Train on 4 and check on the 1 left out, then repeat 5 times. Each row gets a prediction from a model that has **not seen it**. These are called **out-of-fold (OOF)** predictions. We use them to tune blend weights and cutoffs honestly. The folds are locked (seed 42).

---

## 3. Ensemble 1: Logistic Regression + LightGBM

Uses one encoder: `BAAI/bge-base-en-v1.5` (768 numbers per problem, reading the first 300 + last 200 tokens).

```mermaid
flowchart TD
    T["Cleaned text"] --> TF["TF-IDF<br/>43k sparse features"]
    T --> BGE["BGE embedding<br/>768-d"]
    R["Raw text"] --> DOM["21 domain features"]
    T --> SVD["TF-IDF → SVD<br/>100-d"]

    TF --> LRIN["LR input<br/>43,789 features<br/>(TF-IDF + 21 scaled + 0.5×BGE)"]
    DOM --> LRIN
    BGE --> LRIN

    BGE --> LGBIN["LightGBM input<br/>889 features<br/>(768 BGE + 21 raw + 100 SVD)"]
    DOM --> LGBIN
    SVD --> LGBIN

    LRIN --> LR["Ordinal Logistic Regression<br/>C = 0.50<br/>→ p1, p2"]
    LGBIN --> LGB["Ordinal LightGBM<br/>→ p1, p2"]

    LR -- "× 0.70" --> BLEND["Add together<br/>+ keep p2 ≤ p1"]
    LGB -- "× 0.30" --> BLEND
    BLEND --> CUT["Cutoffs<br/>t1 = 0.58, t2 = 0.42"]
    CUT --> OUT([Easy / Medium / Hard])
```

### 3.1 Logistic Regression (the "steady" model)
- Two binary logistic regressions (one for p1, one for p2), `C = 0.50`, no class weights.
- Input is TF-IDF (title words, description words, description letter-pieces), 21 domain features and the BGE embedding.
- Domain features are cleaned with: fill missing with median → `log1p` → standard scaling.
- The embedding is multiplied by 0.5 so it does not drown out the TF-IDF.
- Why it is good: simple, fast, small gap between train and test.

### 3.2 LightGBM (the "tree" model)
- Two tree models (p1 and p2), `num_leaves = 31`, `max_depth = 6`, `learning_rate = 0.03`.
- Input is **dense only** (889 numbers): BGE + 21 raw domain features + 100-d SVD summary of TF-IDF.
- Final trees: 1,129 for p1 and 1,000 for p2. We use early stopping in CV to pick the count.
- Trees find rules like "if constraints are huge and there is a graph, then Hard". But they **overfit a lot** on their own (train 98%, test 64%). That is why they get only 30% of the vote.

### 3.3 Combine (fixed blend)
```
p1_final = 0.70 × p1_LR + 0.30 × p1_LGBM
p2_final = 0.70 × p2_LR + 0.30 × p2_LGBM
```
Then apply cutoffs `t1 = 0.58`, `t2 = 0.42`. The weights are fixed by hand. They are not learned.

---

## 4. Ensemble 2: Linear SVM + Companion MLP (winner)

Uses **three** encoders, all L2-normalized:

| Encoder | Size | Tokens read |
| --- | ---: | --- |
| `gte-Qwen2-1.5B-instruct` | 1,536 | first 768 + last 256 |
| `Qwen3-Embedding-0.6B` | 1,024 | first 768 + last 256 |
| `bge-base-en-v1.5` | 768 | first 300 + last 200 |

Total: 3,328 numbers per problem. Text is cleaned more strictly (website names and formatting tricks removed).

```mermaid
flowchart TD
    T["Cleaned text (v2, shortcut-free)"] --> TF["Pruned TF-IDF<br/>about 19k features"]
    T --> E3["3 embeddings<br/>GTE 1536 + Qwen 1024 + BGE 768"]
    R["Raw text"] --> DOM["40 domain features<br/>(34 + 6 interactions)"]

    TF --> SVMIN["SVM input: 22,328 features<br/>TF-IDF + 40 scaled domain<br/>+ weighted embeddings<br/>(1.0 GTE, 0.8 Qwen, 0.5 BGE)"]
    DOM --> SVMIN
    E3 --> SVMIN

    E3 --> PCA["PCA shrink<br/>160 + 128 + 64"]
    TF --> SVD["SVD 64-d"]
    PCA --> MLPIN["MLP input: 456 features<br/>(PCA + SVD + 40 domain)"]
    SVD --> MLPIN
    DOM --> MLPIN

    SVMIN --> SVM["Calibrated Ordinal Linear SVM<br/>C = 0.06 → p1, p2"]
    MLPIN --> MLP["Ordinal MLP × 3 seeds<br/>→ p1, p2 (average)"]

    SVM --> PLATT1["Platt calibration"]
    MLP --> PLATT2["Platt calibration"]
    PLATT1 -- "≈ 0.29" --> BLEND["Simplex blend<br/>+ keep p2 ≤ p1"]
    PLATT2 -- "≈ 0.71" --> BLEND
    BLEND --> CUT["Cutoffs<br/>t1 = 0.50, t2 = 0.48"]
    CUT --> OUT([Easy / Medium / Hard])
```

### 4.1 Linear SVM
- Two `LinearSVC` models (p1 and p2), `C = 0.06` (strong regularization on purpose).
- An SVM gives a score, not a probability. We wrap it with `CalibratedClassifierCV(cv=3, sigmoid)` to turn scores into probabilities.
- Input is sparse: pruned TF-IDF (about 19k) + 40 scaled domain features + embeddings with weights (GTE 1.0, Qwen 0.8, BGE 0.5). Total 22,328 features.
- Very small train/test gap (about 0.10), so it generalizes well.

### 4.2 Companion MLP (small neural network)
- "Companion" means it is built to **complement** the SVM, since it sees the data in a compressed, non-linear way.
- Input is dense (456 numbers): PCA of the embeddings (160 + 128 + 64), 64-d SVD of TF-IDF, 40 domain features. Each block is scaled so no block dominates.
- Network: `456 → 192 → 64 → 2` (2 outputs = p1 and p2), LayerNorm, SiLU, heavy dropout (0.20 / 0.45 / 0.45), label smoothing 0.05, 33 epochs.
- Trained **3 times with different seeds** (42, 1042, 2042) and averaged. This makes it more stable.

### 4.3 Combine (calibrated blend)
```mermaid
flowchart LR
    A["Raw SVM and MLP<br/>OOF predictions"] --> B["Platt calibration<br/>(fit a, b per model per threshold)"]
    B --> C["Find best blend weights<br/>(SLSQP, weights ≥ 0, sum = 1)"]
    C --> D["Apply to test:<br/>p = w_svm × p_svm + w_mlp × p_mlp"]
```

- **Platt calibration:** a tiny logistic curve `p' = sigmoid(a·logit(p) + b)`. It fixes models that are over- or under-confident, so blending is fair.
- **Simplex blend:** weights are non-negative and add to 1. They are **learned from OOF predictions**, not guessed.

| Threshold | SVM weight | MLP weight |
| --- | ---: | ---: |
| p1 (harder than Easy) | 0.2860 | 0.7140 |
| p2 (Hard) | 0.2811 | 0.7189 |

Then apply cutoffs `t1 = 0.50`, `t2 = 0.48`.

---

## 5. Final step for both: refit, test, choose

```mermaid
flowchart LR
    A["Locked settings<br/>(features, weights, cutoffs)"] --> B["Refit every model<br/>on all 23,189 rows"]
    B --> C["Predict taco_test.csv<br/>(2,494 rows)"]
    C --> D["Compare ensembles"]
    D --> E["Winner: Ensemble 2"]
```

1. Lock everything using CV only.
2. Refit each model on the full training data.
3. Open `taco_test.csv` and predict.
4. Compare and choose.

### Results

| Model | Train Acc | CV Acc | Test Acc | Test Macro F1 | Gap (Train − Test) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7843 | 0.6701 | 0.6492 | 0.6481 | 0.1352 |
| LightGBM | 0.9838 | 0.6547 | 0.6447 | 0.6467 | 0.3390 |
| Linear SVM | 0.7588 | 0.6776 | 0.6608 | 0.6614 | 0.0980 |
| **Ensemble 1** (LR + LightGBM) | 0.8584 | 0.6746 | 0.6636 | 0.6616 | 0.1948 |
| **Ensemble 2** (SVM + MLP) | 0.7648 | 0.6876 | 0.6676 | **0.6716** | **0.0972** |

```mermaid
xychart-beta
    title "Test Macro F1 (higher is better)"
    x-axis ["LightGBM", "LogReg", "LinSVM", "Ens 1", "Ens 2"]
    y-axis "Macro F1" 0.64 --> 0.68
    bar [0.6467, 0.6481, 0.6614, 0.6616, 0.6716]
```

**Why does Ensemble 2 win?** It has better inputs (3 encoders, 40 features). The two models are different types (linear and neural), so they correct each other. The blend is learned, not fixed. It also makes fewer big mistakes (Easy ↔ Hard): **1.40%** vs **2.33%**.

### Ensemble 2 confusion matrix on test (rows = true, columns = predicted)

| | Easy | Medium | Hard |
| --- | ---: | ---: | ---: |
| **Easy** | 370 | 115 | 15 |
| **Medium** | 165 | 560 | 275 |
| **Hard** | 20 | 239 | 735 |

The weak spot is **Medium** (F1 0.585). It is the middle class, so it is confused with both sides.

---

## 6. Concerns found while checking the project

| # | Concern | What to do |
| --- | --- | --- |
| 1 | **Cutoff order in the diagram.** Ensemble 2 is written as "Cutoffs 0.48 / 0.50", but the code uses `t1 = 0.50` (Easy/Medium) and `t2 = 0.48` (Medium/Hard). Ensemble 1 is written as `t1 / t2` (0.58 / 0.42). | Write Ensemble 2 as **0.50 / 0.48** so both follow the same `t1 / t2` order. |
| 2 | **"One-time" test use.** The repo has test results for v1 Step 6, the v2 Ensemble 2 (`v2_opt2_final_test_results.json`) and a v2 stack experiment (`v2_step6b_final_test_results.json`, test F1 0.6567). So the test file was opened more than once. | Say the test set was used for a **final report** per finished model, or say plainly that it was checked for several candidates. Do not claim it was opened once for the whole project. |
| 3 | **CV score is a little optimistic.** Blend weights and cutoffs are tuned on the same OOF predictions that give the CV score (0.6912 vs 0.6716 on test). | Report the **test** score as the real number. Treat CV as the tuning score. |
| 4 | **Test class mix is different.** Train: Easy 31% / Medium 35% / Hard 34%. Test: Easy 20% / Medium 40% / Hard 40%. | Mention it, because this can move the scores. Macro F1 helps, but it does not remove the effect. |
| 5 | **Two CV numbers for Ensemble 1** (0.6739 on the locked v2 folds, 0.6757 on the v1 OOF run). | Always say which folds you mean. This guide uses 0.6739. |
| 6 | **Not checked:** whether PCA and SVD in Ensemble 2 are fit **inside each fold**. The scripts say the folds are leak-free, but I did not read every line of the fold loop. | Quick check in `scripts/run_v2_opt2_gte15b_mlp.py` before you claim "zero leakage". |
| 7 | **Heavy to deploy.** Ensemble 2 needs 3 frozen encoders (a 1.5B-parameter model among them). Ensemble 1 needs 1 small encoder. | Mention the trade-off: Ensemble 1 is lighter, Ensemble 2 is more accurate. |

---

## 7. Where the code is

| Part | File |
| --- | --- |
| Domain features (21 → 40) | `src/v2_features.py` |
| CV folds, metrics, cutoff rule | `src/v2_cv_harness.py` |
| Ensemble 1 saved model | `models/logistic_regression_ensemble/logistic_regression_ensemble.joblib` |
| Ensemble 2 saved model | `models/linear_svm_ensemble/` |
| Ensemble 2 predict code | `src/v2_stage3_predictor.py` |
| Ensemble 2 CV and final test | `scripts/run_v2_opt2_gte15b_cv.py`, `run_v2_opt2_gte15b_mlp.py`, `run_v2_opt2_final_test.py` |
| Full side-by-side comparison | `docs/pipeline_activity_diagram.md` |
