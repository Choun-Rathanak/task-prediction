# Saved Final Models (`models/`)

This directory holds our two final trained 3-class difficulty prediction ensembles (`Easy = 0`, `Medium = 1`, `Hard = 2`), copied from `artifacts/` with clear names indicating each model's core linear algorithm.

| Folder | Model Name | Core Linear Model | 5-Fold CV Macro F1 | Held-Out Test Macro F1 | Severe ±2 Err (CV / Test) | Files |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `logistic_regression_ensemble/` | **Logistic Regression Ensemble (LR + LightGBM)** | Logistic Regression | 0.6739 | 0.6616 | 2.79% / 2.33% | `logistic_regression_ensemble.joblib` (42 MB) |
| `linear_svm_ensemble/` | **Linear SVM Ensemble (Linear SVM + MLP)** *(Winner)* | Linear SVM | **0.6940** | **0.6687** | **1.80% / 1.24%** | `preprocessors_and_svm.joblib`, `mlp_3seed_weights.pt`, `ensemble_config.json` (24 MB) |

---

## How to Load Each Model

### 1. Linear SVM Ensemble (Linear SVM + MLP) — *Winner*

```python
from src.v2_stage3_predictor import Stage3DifficultyPredictor

predictor = Stage3DifficultyPredictor.load("models/linear_svm_ensemble")
```

Requires embeddings from `BAAI/bge-base-en-v1.5`, `Qwen/Qwen3-Embedding-0.6B`, and `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (`ensemble_config.json`).

### 2. Logistic Regression Ensemble (LR + LightGBM) — *Lighter / 1-Encoder*

```python
import joblib

bundle = joblib.load("models/logistic_regression_ensemble/logistic_regression_ensemble.joblib")
# Keys: tfidf_ct, num_lin_pipe, norm_d, lr_m1, lr_m2, num_tree_imp, svd, lgb_m1, lgb_m2, config
# Locked config: {'w_lr': 0.7, 'w_lgbm': 0.3, 't1': 0.58, 't2': 0.42, 'dense_scale': 0.5}
```

Requires embeddings from `BAAI/bge-base-en-v1.5` (`768`-d Head 300 + Tail 200 tokens).
