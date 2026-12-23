# E4 — TF-IDF + SVM (Balanced 3-Class: Easy / Medium / Hard)

Saved E2 title + description TF-IDF features filtered & balanced to 3 classes (Easy=0, Medium=1, Hard=2); train/validation/test = 12000/1500/1500 (4,000 / 500 / 500 per class).
Selection: validation Macro F1, then Weighted F1, then smaller C, then class_weight=None. Seed: 42.
Selected Balanced 3-Class Linear SVM: LinearSVC(class_weight=None, C=0.05, max_iter=10000).
Convergence: 20/20 grid configurations converged.

### Selected Balanced 3-Class Linear SVM (class_weight=None, C=0.05) Performance Table

| Dataset | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| Training | 0.7400 | 0.7483 | 0.7400 | 0.7342 | 0.7342 |
| Validation | 0.6507 | 0.6518 | 0.6507 | 0.6427 | 0.6427 |
| Testing | 0.6180 | 0.6224 | 0.6180 | 0.6083 | 0.6083 |

### Selected Balanced 3-Class RBF SVM (class_weight=None, C=1, original sparse TF-IDF) Performance Table

| Dataset | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| Training | 0.9620 | 0.9624 | 0.9620 | 0.9619 | 0.9619 |
| Validation | 0.6660 | 0.6661 | 0.6660 | 0.6598 | 0.6598 |
| Testing | 0.6373 | 0.6389 | 0.6373 | 0.6307 | 0.6307 |

RBF validation Macro F1 difference vs LinearSVC: +0.0171 (RBF fit 68.60s vs LinearSVC 0.24s).

Validation context: majority macro-F1=0.1667, accuracy=0.3333; logistic_regression macro-F1=0.6366, accuracy=0.6400.
Most frequent LinearSVC test confusions: Medium → Hard: 184; Medium → Easy: 113; Easy → Hard: 93.
Feature caution: leading positive terms should be checked for source/format cues; a high coefficient does not show a causal difficulty signal.
