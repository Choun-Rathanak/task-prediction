"""Isolated worker process for Logistic Regression Ensemble (LR + LightGBM).

Runs strictly without importing PyTorch so macOS never encounters the
LightGBM + PyTorch dual-libomp segmentation fault. Reads newline-delimited
JSON requests from stdin and writes JSON responses to stdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (  # noqa: E402
    NUMERIC_FEATURES,
    clean_text_field,
    combine_ordinal_probas,
    enforce_ordinal_monotonicity,
    extract_numeric_features,
    predict_ordinal_cutoffs,
)

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "logistic_regression_ensemble" / "logistic_regression_ensemble.joblib"
)
SCORE_TO_CLASS = {0: "easy", 1: "medium", 2: "hard"}


def predict_single(bundle: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    title_raw = str(payload.get("title") or "")
    desc_raw = str(payload.get("description") or "")
    sample_io = str(payload.get("sample_io") or "[]")
    bge_vec = np.asarray(payload["bge_embedding"], dtype=np.float32).reshape(1, -1)

    title_clean = clean_text_field(title_raw)
    desc_clean = clean_text_field(desc_raw)

    idx = pd.Index([0])
    num_df = extract_numeric_features(
        pd.Series([title_raw], index=idx),
        pd.Series([desc_raw], index=idx),
        pd.Series([sample_io], index=idx),
        index=idx,
    )
    text_df = pd.DataFrame(
        [{"title": title_clean, "description": desc_clean, "description_raw": desc_raw}],
        index=idx,
    )

    cfg = bundle["config"]
    w_lr = float(cfg["w_lr"])
    w_lgbm = float(cfg["w_lgbm"])
    t1 = float(cfg["t1"])
    t2 = float(cfg["t2"])
    dense_scale = float(cfg["dense_scale"])

    # 1. Shared TF-IDF + L2-normalized BGE
    X_tfidf = bundle["tfidf_ct"].transform(text_df)
    X_bge_norm = bundle["norm_d"].transform(bge_vec).astype(np.float32)

    # 2. Branch A: Hybrid Ordinal Logistic Regression (43,789 features)
    X_num_lin = bundle["num_lin_pipe"].transform(num_df[NUMERIC_FEATURES])
    X_hybrid = sparse.hstack(
        [
            X_tfidf,
            sparse.csr_matrix(X_num_lin),
            sparse.csr_matrix(X_bge_norm * dense_scale),
        ],
        format="csr",
    )
    p1_lr = bundle["lr_m1"].predict_proba(X_hybrid)[:, 1]
    p2_lr = bundle["lr_m2"].predict_proba(X_hybrid)[:, 1]

    # 3. Branch B: Regularized Ordinal LightGBM (889 dense features: 768 BGE + 21 numeric + 100 SVD)
    X_num_tree = bundle["num_tree_imp"].transform(num_df[NUMERIC_FEATURES]).astype(np.float32)
    X_svd = bundle["svd"].transform(X_tfidf).astype(np.float32)
    X_tree = np.hstack([X_bge_norm, X_num_tree, X_svd]).astype(np.float32)
    p1_lgb = bundle["lgb_m1"].predict_proba(X_tree)[:, 1]
    p2_lgb = bundle["lgb_m2"].predict_proba(X_tree)[:, 1]

    # 4. Locked weighted ordinal blend + monotonicity + cutoffs
    p1, p2 = enforce_ordinal_monotonicity(
        w_lr * p1_lr + w_lgbm * p1_lgb,
        w_lr * p2_lr + w_lgbm * p2_lgb,
    )
    score = int(predict_ordinal_cutoffs(p1, p2, t1, t2)[0])
    probs = combine_ordinal_probas(p1, p2)[0]
    p_easy, p_med, p_hard = float(probs[0]), float(probs[1]), float(probs[2])

    return {
        "ok": True,
        "score": score,
        "predicted_class": SCORE_TO_CLASS[score],
        "confidence": round(float(probs[score]), 4),
        "probabilities": {
            "easy": round(p_easy, 4),
            "medium": round(p_med, 4),
            "hard": round(p_hard, 4),
        },
        "p1": round(float(p1[0]), 4),
        "p2": round(float(p2[0]), 4),
    }


def main() -> None:
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL_PATH
    bundle = joblib.load(model_path)
    # Signal readiness to parent process
    sys.stdout.write(json.dumps({"ready": True, "config": bundle["config"]}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "ping":
                resp: dict[str, Any] = {"ok": True, "pong": True}
            else:
                resp = predict_single(bundle, req)
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
