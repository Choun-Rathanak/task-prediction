"""Evaluate the two SERVED final ensembles on the held-out test set (taco_test.csv, N=2,494).

Loads exactly the bundles used by the backend (``models/``) and writes
``results/final_ensembles_test_results.json`` (read by GET /metrics).
No tuning is done; all thresholds/weights come from the saved bundles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_v2_step6b_final_test import load_held_out_test_data  # noqa: E402
from src.v2_cv_harness import (  # noqa: E402
    ARTIFACTS_DIR,
    NUMERIC_FEATURES,
    clean_text_field,
    combine_ordinal_probas,
    enforce_ordinal_monotonicity,
    extract_numeric_features,
    predict_ordinal_cutoffs,
)
from src.v2_stage3_predictor import Stage3DifficultyPredictor  # noqa: E402

OUT = ROOT / "results" / "final_ensembles_test_results.json"


def metrics(y, p, name, desc, members):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    return {
        "name": name,
        "description": desc,
        "members": members,
        "accuracy": float(accuracy_score(y, p)),
        "macro_precision": float(pr),
        "macro_recall": float(rc),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
    }


def eval_lr(test_df, X_bge):
    bundle = joblib.load(ROOT / "models" / "logistic_regression_ensemble" / "logistic_regression_ensemble.joblib")
    cfg = bundle["config"]
    idx = test_df.index
    title_raw = test_df["title_raw"].astype(str)
    desc_raw = test_df["description_raw"].astype(str)
    sio = test_df["sample_io"].fillna("[]").astype(str)
    num_df = extract_numeric_features(title_raw, desc_raw, sio, index=idx)
    text_df = pd.DataFrame(
        {
            "title": title_raw.map(clean_text_field),
            "description": desc_raw.map(clean_text_field),
            "description_raw": desc_raw,
        },
        index=idx,
    )
    X_tfidf = bundle["tfidf_ct"].transform(text_df)
    X_bge_n = bundle["norm_d"].transform(X_bge).astype(np.float32)
    X_num_lin = bundle["num_lin_pipe"].transform(num_df[NUMERIC_FEATURES])
    X_h = sparse.hstack(
        [X_tfidf, sparse.csr_matrix(X_num_lin), sparse.csr_matrix(X_bge_n * float(cfg["dense_scale"]))],
        format="csr",
    )
    p1_lr = bundle["lr_m1"].predict_proba(X_h)[:, 1]
    p2_lr = bundle["lr_m2"].predict_proba(X_h)[:, 1]
    X_num_tree = bundle["num_tree_imp"].transform(num_df[NUMERIC_FEATURES]).astype(np.float32)
    X_svd = bundle["svd"].transform(X_tfidf).astype(np.float32)
    X_tree = np.hstack([X_bge_n, X_num_tree, X_svd]).astype(np.float32)
    p1_g = bundle["lgb_m1"].predict_proba(X_tree)[:, 1]
    p2_g = bundle["lgb_m2"].predict_proba(X_tree)[:, 1]
    w_lr, w_g = float(cfg["w_lr"]), float(cfg["w_lgbm"])
    p1, p2 = enforce_ordinal_monotonicity(w_lr * p1_lr + w_g * p1_g, w_lr * p2_lr + w_g * p2_g)
    return predict_ordinal_cutoffs(p1, p2, float(cfg["t1"]), float(cfg["t2"]))


def eval_svm(test_df):
    pred = Stage3DifficultyPredictor.load(ROOT / "models" / "linear_svm_ensemble")
    X_gte = np.load(ARTIFACTS_DIR / "test_gte_qwen2_15b.npy")
    X_qwen = np.load(ARTIFACTS_DIR / "test_qwen3_emb_06b.npy")
    X_bge = np.load(ARTIFACTS_DIR / "test_bge_head_tail.npy")
    out = pred.predict_from_embeddings(test_df, X_gte=X_gte, X_qwen=X_qwen, X_bge=X_bge)
    return np.asarray(out["y_pred"])


def main() -> None:
    test_df, y, X_bge = load_held_out_test_data()
    print("test rows", len(y), flush=True)
    p_lr = eval_lr(test_df, X_bge)
    print("LR done", flush=True)
    p_svm = eval_svm(test_df)
    print("SVM done", flush=True)
    res = {
        "test_rows": int(len(y)),
        "models": [
            metrics(
                y, p_lr, "Logistic Regression Ensemble",
                "Hybrid ordinal Logistic Regression + LightGBM (weighted blend, locked cutoffs).",
                ["Logistic Regression", "LightGBM"],
            ),
            metrics(
                y, p_svm, "Linear SVM Ensemble",
                "Calibrated Linear SVM + TensorFlow ordinal MLP (simplex-weighted blend, locked cutoffs).",
                ["Linear SVM", "TensorFlow Ordinal MLP"],
            ),
        ],
    }
    OUT.write_text(json.dumps(res, indent=2))
    for m in res["models"]:
        print(m["name"], {k: round(m[k], 4) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")})


if __name__ == "__main__":
    main()
