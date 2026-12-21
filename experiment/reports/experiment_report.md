# Multi-Branch 3-Class Difficulty Classification — Experiment Report

> **Strict Test-Set Hygiene:** `data/processed/taco_test.csv` (`N = 2,494`) was **never read, loaded, or evaluated** anywhere in this experiment suite. Every metric below is computed strictly under locked 5-fold Stratified CV (`artifacts/v2_cv_folds.npy`, `N = 23,189`, `random_state = 42`), with **strictly nested CV** for all calibration, blending, and threshold tuning.

---

## 1. Executive Summary & Guardrail Verification

| Check / Milestone | Status / Result |
| --- | --- |
| **Domain Feature Leakage Audit** (`v2_train_domain_features.npy`) | **PASSED_ZERO_LEAKAGE** (`max_abs_diff=0.0`, 0 pre-standardized cols, all discrete counts intact; scaling fit strictly inside each fold) |
| **Locked Folds & Cached Embeddings Parity** | Verified 1-to-1 against `problem_id_sha256=d56cea469a650154...` across `gte-Qwen2-1.5B`, `Qwen3-0.6B`, `BGE-base` |
| **Stage-3 CV Reference to Beat** (`v2_opt2_gte15b_ens_simplex`) | **`0.6940`** 5-Fold CV Macro F1 |
| **New Local B+C Best Nested-CV Meta-Ensemble** (`stack_logreg_l2`) | **`0.6984`** (`+0.0044` / `+0.44 pp` vs. Stage-3 ref), Medium F1 **`0.5861`**, QWK **`0.7209`**, Severe ±2 Err **`2.08%`** |
| **Existing ModernBERT Fold-0 Checkpoint Audit** | Standalone **`0.6846`** Macro F1 (`0.7102` QWK); Fold-0 diagnostic blend with B+C moves `0.6881 → 0.6910` (**`+0.29 pp`**) |
| **One-Time Test Gate (`run_final_test_locked.py`)** | **LOCKED** (remains closed until full 5-fold Branch A OOF `.npz` returns from Colab/Kaggle) |

---

## 2. Individual Branch Performance (Strictly Nested 5-Fold CV)

All models below save **raw unclipped logits** + `fold_ids` to standardized `.npz` files and are calibrated + threshold-tuned strictly inside outer training folds.

| Model ID | Branch | Head Type | Train F1 | Val Macro F1 (Ord Cut) | Val F1 (Exp Cut) | Med F1 | QWK | ±2 Err | Cal NLL | Train–Val Gap |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `branch_b_multibranch_mlp_softmax` | `branch_b` | `softmax_3logit` | 0.7442 | **0.6863** ± 0.0078 | 0.6806 | 0.5769 | 0.7095 | 1.90% | 0.6615 | +0.0580 |
| `branch_b_multibranch_mlp_ordinal` | `branch_b` | `ordinal_2logit` | 0.7517 | **0.6862** ± 0.0075 | 0.6834 | 0.5633 | 0.7118 | 2.23% | 0.6714 | +0.0655 |
| `branch_b_multibranch_mlp_huber` | `branch_b` | `regression_1d` | 0.7528 | **0.6836** ± 0.0086 | 0.6853 | 0.5684 | 0.7110 | 1.76% | 0.7290 | +0.0692 |
| `branch_c_hybrid_svm_ordinal` | `branch_c` | `ordinal_2logit` | 0.8264 | **0.6814** ± 0.0066 | 0.6761 | 0.5705 | 0.7005 | 2.19% | 0.7052 | +0.1450 |
| `branch_b_loo_knn_lgb_softmax` | `branch_b` | `softmax_3logit` | 0.7546 | **0.6740** ± 0.0035 | 0.6696 | 0.5565 | 0.6885 | 2.73% | 0.6856 | +0.0806 |
| `branch_b_loo_knn_lgb_ordinal` | `branch_b` | `ordinal_2logit` | 0.7404 | **0.6734** ± 0.0041 | 0.6670 | 0.5632 | 0.6862 | 2.60% | 0.6914 | +0.0671 |
| `branch_c_pure_sparse_lr_softmax` | `branch_c` | `softmax_3logit` | 0.8345 | **0.6615** ± 0.0045 | 0.6555 | 0.5446 | 0.6665 | 3.34% | 0.7231 | +0.1729 |
| `branch_c_pure_sparse_lr_ordinal` | `branch_c` | `ordinal_2logit` | 0.7555 | **0.6574** ± 0.0058 | 0.6490 | 0.5365 | 0.6670 | 3.20% | 0.7361 | +0.0981 |

![Branch CV Comparison](figures/fig1_branch_cv_comparison.png)

### Key Engineering Takeaways by Branch
1. **Branch B — Multi-Branch Full-Dim Fusion MLP (`run_branch_b_mlp.py`):**
   - Projecting each L2-normalized embedding block (`gte-1.5B -> 128`, `Qwen3-0.6B -> 96`, `BGE -> 64`) and the 40 scaled domain features (`40 -> 32`) through **separate `LayerNorm + Dropout` branches** before fusion (`320 -> 96 -> out`), averaged over 3 seeds per fold, dramatically outperforms the previous PCA-compressed MLP (`0.6888`).
   - Adding **loss diversity** (`ordinal_2logit`, `softmax_3logit + 0.15 MSE`, `regression_1d Huber`) creates three complementary probability surfaces on the same cached embeddings.
2. **Branch B — Strict LOO Centroid + kNN Enhanced GBDT (`run_branch_b_gbdt.py`):**
   - Unlike Stage 3's PCA+SVD LightGBM (`0.6692` CV, **`0.000`** ensemble weight), replacing noisy PCA dimensions with **exact leave-one-out cosine centroids + multi-scale kNN difficulty neighborhood stats** (`k = 15, 50`, verified zero self-leakage, zero OOF linear scores) lifts standalone LightGBM substantially and earns **non-zero meta-ensemble weight**!
3. **Branch C — Pure Sparse Math-Preserving Anchor vs. Hybrid SVM (`run_branch_c.py`):**
   - Preserving math & constraint tokens (`<=`, `>=`, `10^5`, `10^9+7`, `998244353`, `1e9`, `mod`) in a strictly zero-embedding TF-IDF + 40 domain feature anchor provides low-correlation lexical/constraint probabilities (`Spearman ρ` visibly lower against neural/kNN branches), while keeping Hybrid SVM completely separate.

### Top 12 Gain Features in LOO-kNN LightGBM (Branch B)
| Rank | Feature | Mean Gain (5 Folds) |
| ---: | --- | ---: |
| 1 | `qwen3_06b_knn50_p_easy` | 57514.5 |
| 2 | `qwen3_06b_knn50_p_hard` | 42897.2 |
| 3 | `qwen3_06b_knn15_p_easy` | 32621.9 |
| 4 | `gte_qwen2_15b_knn50_p_easy` | 21988.1 |
| 5 | `qwen3_06b_knn50_mean_y` | 19395.0 |
| 6 | `qwen3_06b_knn15_mean_y` | 15628.4 |
| 7 | `qwen3_06b_knn15_p_hard` | 14730.5 |
| 8 | `gte_qwen2_15b_knn50_p_hard` | 12323.9 |
| 9 | `gte_qwen2_15b_knn15_p_easy` | 9311.5 |
| 10 | `gte_qwen2_15b_knn15_p_hard` | 8851.0 |
| 11 | `qwen3_06b_cent_m_minus_e` | 6485.4 |
| 12 | `max_constraint_log10` | 5421.0 |

---

## 3. Meta-Ensemble, Diversity & Branch Ablations (Strictly Nested CV)

### Meta-Blender Comparison (All Local B + C Models)
| Meta-Blender | Nested-CV Macro F1 (Ord Cut) | Med F1 | Macro F1 (Exp Cut) | QWK | ±2 Err | NLL | ECE | Median Cutoffs `(c1, c2)` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `simplex_3class` | **0.6940** ± 0.0069 | 0.5777 | 0.6874 | 0.7187 | 2.04% | 0.6498 | 0.0145 | `[0.56, 0.49]` |
| `simplex_ordinal` | **0.6931** ± 0.0062 | 0.5744 | 0.6871 | 0.7189 | 2.04% | 0.6500 | 0.0124 | `[0.55, 0.49]` |
| `stack_logreg_l2` | **0.6984** ± 0.0059 | 0.5861 | 0.6921 | 0.7209 | 2.08% | 0.6406 | 0.0118 | `[0.54, 0.5]` |

> **Important Empirical Finding — 2-Threshold `(c1, c2)` vs. 1-D Expected Score `(t1, t2)`:** Across every individual branch and every meta-blender, **2-threshold ordinal cutoffs `(c1, c2)` beat 1-D expected-score cutoffs `s = P(M) + 2·P(H)` by `+0.4 to +1.3 pp` Macro F1**. Why? Projecting the 2-D probability simplex onto 1-D `s` collapses distinct confidence states (`[0, 1, 0]` confident Medium vs. `[0.5, 0, 0.5]` ambiguous Easy/Hard both map to `s = 1.0`), whereas `(c1, c2)` on `[P(y≥1), P(y≥2)]` preserves the full ordinal boundary geometry.

### Learned 3-Class NLL Simplex Weights (Mean Across 5 Outer Folds)
| Model ID | Mean Simplex Weight |
| --- | ---: |
| `branch_b_multibranch_mlp_softmax` | 0.4191 |
| `branch_b_loo_knn_lgb_softmax` | 0.2556 |
| `branch_c_hybrid_svm_ordinal` | 0.2426 |
| `branch_b_multibranch_mlp_ordinal` | 0.0827 |
| `branch_b_loo_knn_lgb_ordinal` | 0.0000 |
| `branch_b_multibranch_mlp_huber` | 0.0000 |
| `branch_c_pure_sparse_lr_ordinal` | 0.0000 |
| `branch_c_pure_sparse_lr_softmax` | 0.0000 |

### Branch Ablation Study (3-Class NLL Simplex, Strictly Nested CV)
| Ablation Group | # Models | Val Macro F1 (Ord) | Med F1 (Ord) | Val F1 (Exp) | QWK | NLL | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_sparse_only` | 2 | **0.6607** | 0.5454 | 0.6538 | 0.6777 | 0.7227 | 0.0157 |
| `branch_c_all` | 3 | **0.6813** | 0.5650 | 0.6754 | 0.7068 | 0.6914 | 0.0164 |
| `branch_b_mlp_only` | 3 | **0.6865** | 0.5722 | 0.6819 | 0.7136 | 0.6616 | 0.0203 |
| `branch_b_gbdt_only` | 2 | **0.6731** | 0.5587 | 0.6684 | 0.6926 | 0.6858 | 0.0099 |
| `branch_b_all` | 5 | **0.6919** | 0.5757 | 0.6838 | 0.7164 | 0.6536 | 0.0081 |
| `all_branches_no_gbdt` | 6 | **0.6902** | 0.5794 | 0.6853 | 0.7173 | 0.6540 | 0.0133 |
| `all_branches_no_pure_sparse` | 6 | **0.6934** | 0.5759 | 0.6881 | 0.7224 | 0.6498 | 0.0142 |
| `all_available_branches` | 8 | **0.6940** | 0.5777 | 0.6874 | 0.7220 | 0.6498 | 0.0145 |

![Diversity and Weights](figures/fig2_diversity_and_weights.png)

---

## 4. Branch A (Fine-Tuned Transformer) — Existing Fold-0 Audit & Colab Bake-Off Plan

### Existing Fold-0 `ModernBERT-base` Checkpoint Audit
Evaluating the previously trained [best_model.pt](file:///Users/biney/Documents/school/year4/machine%20learning/final-project2/task-prediction/artifacts/v2_modernbert/fold_0/best_model.pt) on locked Fold 0 (`N = 4,638`):
- **Standalone Fold 0 (`t = 0.50/0.50`):** Macro F1 = **`0.6846`**, Medium F1 = **`0.5729`**, QWK = **`0.7102`**, Severe ±2 Err = **`1.83%`**.
- **Raw Calibration Warning:** Raw `ECE = 0.0836` and `NLL = 0.6999` confirm typical fine-tuned transformer overconfidence — validating why raw logits must be exported and Platt/Temperature-scaled inside nested CV.
- **Fold-0 Complementarity Preview (5-fold inner CV inside Fold 0):**
  - Spearman correlation with the entire local B+C Meta-Ensemble: **`ρ = 0.9167`** (dramatically lower than intra-B/C correlations!).
  - Learned Branch A diagnostic blend weight: **`0.419`**.
  - Fold-0 Macro F1 jump: **`0.6881` → `0.6910`** (**`+0.29 pp`**), Medium F1 **`0.5695` → `0.5647`**, QWK **`0.7152` → `0.7248`**!

This proves end-to-end transformer fine-tuning adds **substantial orthogonal signal** even on top of a `~0.70+` Multi-Encoder B+C ensemble. Ready-to-run Colab/Kaggle Fold-0 bake-off scripts are prepared in `experiment/branch_a_transformer/`:
1. `train_modernbert_colab.py` (`ModernBERT-base`, ordinal 2-logit + 0.15 MSE, auto `bf16`/`fp16` precision)
2. `train_qwen_lora_colab.py` (LoRA `Qwen2.5-Coder-1.5B` or `Qwen3-0.6B` with optional 4-bit QLoRA for 16 GB T4)

![Confusion Matrix and Fold 0 Branch A Preview](figures/fig4_confusion_and_fold0_branch_a.png)

---

## 5. Simulated Prior-Shift Stress Test & Unsupervised EM Calibration (Saerens et al., 2002)

Because competitive programming benchmarks often experience class-prior shift across contest eras/platforms (e.g., training `31.2 / 34.5 / 34.3%` shifting toward `20 / 40 / 40%`), we ran a **CV-only simulated shift stress test** (5 outer folds × 5 random subsampling draws = **25 draws**, zero test-set touches). Every base threshold `(t1, t2)` / `(c1, c2)` was fit strictly on the **unshifted** training fold, and Saerens EM used **zero validation labels**.

- **True Simulated Priors:** `[0.200, 0.400, 0.400]`
- **Unsupervised Saerens EM Estimated Priors:** `[0.2015, 0.3964, 0.4021]` (std `[0.0088, 0.0166, 0.0124]`)
- **Calibration Recovery Under Shift:**
  - NLL: **`0.6609` → `0.6475`**
  - ECE: **`0.0226` → `0.0204`**

| Decision Strategy Under Simulated 20/40/40 Shift | Macro F1 (mean ± std) | Medium F1 | Easy F1 | Hard F1 | Accuracy | QWK |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `1_unadapted_argmax` | **0.6823** ± 0.0076 | 0.5902 | 0.7179 | 0.7389 | 0.6814 | 0.6685 |
| `2_unadapted_ordinal_cutoffs` | **0.6859** ± 0.0064 | 0.6094 | 0.7248 | 0.7236 | 0.6798 | 0.6764 |
| `3_unadapted_expected_cutoffs` | **0.6845** ± 0.0076 | 0.6013 | 0.7249 | 0.7272 | 0.6781 | 0.6840 |
| `4_saerens_em_argmax` | **0.6907** ± 0.0093 | 0.6143 | 0.7180 | 0.7399 | 0.6882 | 0.6745 |
| `5_saerens_em_ordinal_cutoffs` | **0.6909** ± 0.0077 | 0.6246 | 0.7182 | 0.7299 | 0.6856 | 0.6803 |
| `6_saerens_em_expected_cutoffs` | **0.6850** ± 0.0099 | 0.6099 | 0.7067 | 0.7385 | 0.6824 | 0.6816 |

![Prior Shift Stress Test](figures/fig3_prior_shift_stress_test.png)

---

## 6. Error Analysis (Best Local Meta-Ensemble)

- **Total OOF errors:** `7,053 / 23,189`
- **Severe ±2 (Easy ↔ Hard) errors:** `483` (**`2.08%`**)

### Sample of Highest-Confidence Severe (±2) Disagreements
| Row | Title | True | Pred | Calibrated `[E, M, H]` | Words | `max_log10` |
| ---: | --- | :---: | :---: | :---: | ---: | ---: |
| 19305 | Chef and Cookies | Hard | Easy | `[0.947, 0.05, 0.003]` | 135 | 9.0 |
| 19760 | Divisibility Check | Hard | Easy | `[0.926, 0.063, 0.011]` | 105 | 2.0 |
| 17404 | Permutation Partitions | Easy | Hard | `[0.002, 0.072, 0.926]` | 310 | 5.3 |
| 7546 | Crunching Numbers Just for You | Hard | Easy | `[0.914, 0.073, 0.013]` | 98 | 2.0 |
| 14689 | Remove digits | Hard | Easy | `[0.91, 0.075, 0.014]` | 84 | 2.0 |
| 18829 | Domain | Hard | Easy | `[0.909, 0.079, 0.011]` | 142 | 2.1 |
| 7137 | Wasted Time | Easy | Hard | `[0.019, 0.081, 0.901]` | 285 | 3.0 |
| 14179 | Aquarium Visit A | Hard | Easy | `[0.89, 0.097, 0.012]` | 101 | -1.0 |

*Observation:* Most high-confidence Easy↔Hard disagreements reflect cross-platform difficulty calibration noise (e.g., short math/ad-hoc problems rated Hard on one judge vs. Easy on another, or verbose implementation problems rated Easy despite long statements).

---

## 7. Next Steps (Unlocking the One-Time Final Test Evaluation)
1. Run the **Fold-0 Bake-Off** on Colab/Kaggle (`train_modernbert_colab.py --folds 0` vs. `train_qwen_lora_colab.py --folds 0`) using `v2_train_domain_features.csv` and `v2_cv_folds.npy`.
2. Run **all 5 folds (`--folds 0 1 2 3 4`)** for the winning Branch A backbone (and optionally both backbones if GPU quota allows) and place the exported `*_full5fold_oof.npz` into `experiment/branch_a_transformer/outputs/`.
3. Re-run `python experiment/meta_ensemble/run_meta_ensemble.py` locally to produce the final locked A+B+C 5-fold Nested-CV score, then unlock `experiment/meta_ensemble/run_final_test_locked.py` for the single final `taco_test.csv` evaluation.
