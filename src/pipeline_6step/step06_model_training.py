"""STEP 06 — Model Training: leak-free 5-fold CV runner, FAST_DEMO mode & summary export.

Fits every scaler, vectorizer, PCA reducer, classifier, and ordinal cutoff strictly
inside each training fold. Supports a quick ``FAST_DEMO=True`` mode for live notebook
execution alongside verified full 5-fold CV diagnostics from the Stage-3 champion.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.pipeline_6step.config import (
    OUTPUTS_DIR,
    RANDOM_SEED,
    V2_OOF_DIR,
    ensure_repo_on_path,
    get_tf_device,
)
from src.pipeline_6step.step03_feature_engineering import (
    build_numeric_scaler,
    build_tfidf_transformer,
)
from src.pipeline_6step.step04_dataset_splitting import make_stratified_train_val_split
from src.pipeline_6step.step05_model_selection import (
    compute_detailed_metrics,
    create_model,
    load_historical_lr_ensemble_test_benchmark,
    load_historical_test_benchmark,
    load_verified_experiment_tracker,
)

ensure_repo_on_path()
from src.v2_cv_harness import (  # noqa: E402
    evaluate_cv_predictions,
    fast_macro_f1_3class,
    iter_v2_folds,
    predict_ordinal_cutoffs,
)


def tune_ordinal_cutoffs_inner(
    p1: np.ndarray,
    p2: np.ndarray,
    y_true: np.ndarray,
    grid_t1: np.ndarray | None = None,
    grid_t2: np.ndarray | None = None,
) -> tuple[float, float]:
    """Grid-search ordinal cutoffs ``(t1, t2)`` strictly on inner training/holdout probs."""
    t1_vals = grid_t1 if grid_t1 is not None else np.arange(0.42, 0.62, 0.02)
    t2_vals = grid_t2 if grid_t2 is not None else np.arange(0.38, 0.58, 0.02)

    y_arr = np.asarray(y_true, dtype=int)
    best_f1 = -1.0
    best_pair = (0.50, 0.50)
    for t1 in t1_vals:
        for t2 in t2_vals:
            yp = predict_ordinal_cutoffs(p1, p2, float(t1), float(t2))
            score = fast_macro_f1_3class(y_arr, yp)
            if score > best_f1:
                best_f1 = score
                best_pair = (round(float(t1), 2), round(float(t2), 2))
    return best_pair


def _build_fold_matrices(
    train_df: pd.DataFrame,
    dom_df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    model_name: str,
    embeddings: dict[str, np.ndarray] | None,
    use_tfidf: bool,
    pca_dim: int,
    random_state: int,
) -> tuple[Any, Any]:
    """Fit all feature transformers strictly on ``tr_idx`` and transform both splits."""
    num_pipe = build_numeric_scaler(list(dom_df.columns))
    X_tr_num = num_pipe.fit_transform(dom_df.iloc[tr_idx]).astype(np.float32)
    X_va_num = num_pipe.transform(dom_df.iloc[va_idx]).astype(np.float32)

    is_dense_model = model_name in ("lgb_ordinal", "mlp_ordinal")

    if is_dense_model:
        blocks_tr = [X_tr_num]
        blocks_va = [X_va_num]
        if embeddings:
            for key, arr in embeddings.items():
                n_comp = min(pca_dim, arr.shape[1], len(tr_idx) - 1)
                pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=random_state)
                blocks_tr.append(pca.fit_transform(arr[tr_idx]).astype(np.float32))
                blocks_va.append(pca.transform(arr[va_idx]).astype(np.float32))
        X_tr = np.hstack(blocks_tr).astype(np.float32)
        X_va = np.hstack(blocks_va).astype(np.float32)
        if model_name == "mlp_ordinal":
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr).astype(np.float32)
            X_va = sc.transform(X_va).astype(np.float32)
        return X_tr, X_va

    # Linear / SVM models: use fast dense BLAS path when TF-IDF is disabled; sparse CSR when TF-IDF is enabled
    weights = {"gte15b": 1.0, "qwen3": 0.8, "bge": 0.5}
    if not use_tfidf:
        dense_tr = [X_tr_num]
        dense_va = [X_va_num]
        if embeddings:
            for key, arr in embeddings.items():
                w = float(weights.get(key, 0.7))
                dense_tr.append((arr[tr_idx] * w).astype(np.float32))
                dense_va.append((arr[va_idx] * w).astype(np.float32))
        return np.hstack(dense_tr).astype(np.float32), np.hstack(dense_va).astype(np.float32)

    tf = build_tfidf_transformer(pruned=True)
    sparse_tr = [tf.fit_transform(train_df.iloc[tr_idx]), sparse.csr_matrix(X_tr_num)]
    sparse_va = [tf.transform(train_df.iloc[va_idx]), sparse.csr_matrix(X_va_num)]
    if embeddings:
        for key, arr in embeddings.items():
            w = float(weights.get(key, 0.7))
            sparse_tr.append(sparse.csr_matrix(arr[tr_idx] * w))
            sparse_va.append(sparse.csr_matrix(arr[va_idx] * w))
    return sparse.hstack(sparse_tr, format="csr"), sparse.hstack(sparse_va, format="csr")


def run_leakfree_cv_experiment(
    train_df: pd.DataFrame,
    dom_df: pd.DataFrame,
    folds: np.ndarray,
    model_name: str = "lr_ordinal",
    embeddings: dict[str, np.ndarray] | None = None,
    use_tfidf: bool = False,
    fast_demo: bool = True,
    tune_cutoffs: bool = True,
    random_state: int = RANDOM_SEED,
    device: str | None = None,
    model_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a leak-free 5-fold CV training & evaluation loop on the 23,189 training rows.

    When ``fast_demo=True``, uses compact PCA dimensions and fast model settings so the
    full 5-fold CV finishes quickly on a laptop while still fitting strictly inside folds.
    """
    t0 = time.perf_counter()
    y = train_df["y_3class"].to_numpy(dtype=int)
    splits = iter_v2_folds(folds)
    pca_dim = 48 if fast_demo else 96
    resolved_device = device.upper() if device else get_tf_device()

    model_kwargs: dict[str, Any] = dict(model_overrides or {})
    if model_name == "lgb_ordinal" and fast_demo:
        model_kwargs.setdefault("n_estimators", 140)
    elif model_name == "mlp_ordinal" and fast_demo:
        model_kwargs.setdefault("max_epochs", 14)
        model_kwargs.setdefault("patience", 4)

    fold_train_true: list[np.ndarray] = []
    fold_train_preds: list[np.ndarray] = []
    fold_val_preds: list[np.ndarray] = []
    fold_cutoffs: list[tuple[float, float]] = []
    oof_probs = np.zeros((len(y), 3), dtype=np.float32)

    for k, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = _build_fold_matrices(
            train_df=train_df,
            dom_df=dom_df,
            tr_idx=tr_idx,
            va_idx=va_idx,
            model_name=model_name,
            embeddings=embeddings,
            use_tfidf=use_tfidf,
            pca_dim=pca_dim,
            random_state=random_state + k,
        )
        y_tr = y[tr_idx]

        # Inner leak-free cutoff tuning (strictly inside tr_idx — never touches va_idx)
        t1, t2 = 0.50, 0.50
        if tune_cutoffs and model_name != "lr_multiclass":
            in_tr, in_va = make_stratified_train_val_split(y_tr, val_size=0.15, random_state=random_state + k)
            inner_model = create_model(
                model_name, random_state=random_state + k, device=resolved_device, **model_kwargs
            )
            inner_model.fit(X_tr[in_tr], y_tr[in_tr])
            p1_in, p2_in = inner_model.predict_cumulative(X_tr[in_va])
            t1, t2 = tune_ordinal_cutoffs_inner(p1_in, p2_in, y_tr[in_va])
        fold_cutoffs.append((t1, t2))

        # Fit final fold model on 100% of tr_idx
        model = create_model(
            model_name, random_state=random_state + k, device=resolved_device, **model_kwargs
        )
        model.fit(X_tr, y_tr)

        if model_name == "lr_multiclass":
            tr_pred = model.predict(X_tr)
            va_pred = model.predict(X_va)
            oof_probs[va_idx] = model.predict_proba(X_va).astype(np.float32)
        else:
            tr_pred = model.predict(X_tr, t1=t1, t2=t2)
            va_pred = model.predict(X_va, t1=t1, t2=t2)
            oof_probs[va_idx] = model.predict_proba(X_va).astype(np.float32)

        fold_train_true.append(y_tr)
        fold_train_preds.append(tr_pred)
        fold_val_preds.append(va_pred)

    cv_eval = evaluate_cv_predictions(
        y_true=y,
        folds=folds,
        fold_train_true=fold_train_true,
        fold_train_preds=fold_train_preds,
        fold_val_preds=fold_val_preds,
    )
    detailed_oof = compute_detailed_metrics(y, cv_eval["oof_preds"])
    elapsed_sec = round(time.perf_counter() - t0, 2)

    return {
        "mode": "FAST_DEMO_5FOLD_CV" if fast_demo else "FULL_5FOLD_CV",
        "model_name": model_name,
        "use_tfidf": use_tfidf,
        "embeddings_used": sorted(list(embeddings.keys())) if embeddings else [],
        "device": resolved_device if model_name == "mlp_ordinal" else "CPU",
        "runtime_sec": elapsed_sec,
        "fold_cutoffs": fold_cutoffs,
        "train_macro_f1": round(cv_eval["train_macro_f1"], 4),
        "val_macro_f1": round(cv_eval["val_macro_f1"], 4),
        "val_macro_f1_std": round(cv_eval["val_macro_f1_std"], 4),
        "medium_f1": round(cv_eval["medium_f1"], 4),
        "train_val_gap": round(cv_eval["train_val_gap"], 4),
        "qwk": round(cv_eval["qwk"], 4),
        "severe_err_pct": round(cv_eval["severe_err_rate"] * 100.0, 2),
        "val_accuracy": round(cv_eval["val_accuracy"], 4),
        "per_class_oof": detailed_oof["per_class"],
        "confusion_matrix_oof": detailed_oof["confusion_matrix"],
        "per_fold": cv_eval["per_fold"],
    }


def load_champion_cv_oof_diagnostics(
    y_true: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Load verified Linear SVM Ensemble (Linear SVM + MLP) 5-fold CV OOF predictions & tracker metrics from disk."""
    tracker = load_verified_experiment_tracker().set_index("exp_id")
    exp_id = "v2_opt2_gte15b_ens_simplex"
    row = tracker.loc[exp_id]

    cumul_path = V2_OOF_DIR / f"{exp_id}_cumul_oof.npy"
    cumul = np.load(cumul_path)
    # Apply the locked Stage-3 cutoffs (0.50, 0.48) to inspect OOF confusion matrix & per-class F1
    y_pred_oof = predict_ordinal_cutoffs(cumul[:, 0], cumul[:, 1], 0.50, 0.48)
    detailed = compute_detailed_metrics(y_true, y_pred_oof)

    # Fold-wise breakdown using locked cutoffs
    per_fold_val: list[dict[str, Any]] = []
    for k, (_, va_idx) in enumerate(iter_v2_folds(folds)):
        m = compute_detailed_metrics(y_true[va_idx], y_pred_oof[va_idx])
        per_fold_val.append(
            {
                "fold": int(k),
                "val_macro_f1": round(m["macro_f1"], 4),
                "medium_f1": round(m["medium_f1"], 4),
                "qwk": round(m["qwk"], 4),
                "severe_err_pct": round(m["severe_err_rate"] * 100.0, 2),
            }
        )

    return {
        "exp_id": exp_id,
        "model_label": "Linear SVM Ensemble (Linear SVM + MLP)",
        "family": "Linear SVM",
        "locked_cutoffs": [0.50, 0.48],
        "tracker_cv_metrics": {
            "train_macro_f1": round(float(row["train_macro_f1"]), 4),
            "val_macro_f1": round(float(row["val_macro_f1"]), 4),
            "val_macro_f1_std": round(float(row["val_macro_f1_std"]), 4),
            "medium_f1": round(float(row["medium_f1"]), 4),
            "train_val_gap": round(float(row["train_val_gap"]), 4),
            "qwk": round(float(row["qwk"]), 4),
            "severe_err_pct": round(float(row["severe_err_rate"]) * 100.0, 2),
        },
        "pooled_oof_at_locked_cutoffs": {
            "macro_f1": round(detailed["macro_f1"], 4),
            "accuracy": round(detailed["accuracy"], 4),
            "qwk": round(detailed["qwk"], 4),
            "severe_err_pct": round(detailed["severe_err_rate"] * 100.0, 2),
            "per_class": detailed["per_class"],
            "confusion_matrix": detailed["confusion_matrix"],
        },
        "per_fold_locked_cutoffs": per_fold_val,
        "historical_held_out_test": load_historical_test_benchmark(),
    }


def load_lr_ensemble_cv_oof_diagnostics(
    y_true: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Load verified Logistic Regression Ensemble (LR + LightGBM) 5-fold CV OOF predictions & tracker metrics from disk."""
    tracker = load_verified_experiment_tracker().set_index("exp_id")
    exp_id = "v2_base_ensemble_ordinal"
    row = tracker.loc[exp_id]

    cumul_path = V2_OOF_DIR / f"{exp_id}_cumul_oof.npy"
    cumul = np.load(cumul_path)
    # Apply the locked v1 cutoffs (0.58, 0.42) to inspect OOF confusion matrix & per-class F1
    y_pred_oof = predict_ordinal_cutoffs(cumul[:, 0], cumul[:, 1], 0.58, 0.42)
    detailed = compute_detailed_metrics(y_true, y_pred_oof)

    per_fold_val: list[dict[str, Any]] = []
    for k, (_, va_idx) in enumerate(iter_v2_folds(folds)):
        m = compute_detailed_metrics(y_true[va_idx], y_pred_oof[va_idx])
        per_fold_val.append(
            {
                "fold": int(k),
                "val_macro_f1": round(m["macro_f1"], 4),
                "medium_f1": round(m["medium_f1"], 4),
                "qwk": round(m["qwk"], 4),
                "severe_err_pct": round(m["severe_err_rate"] * 100.0, 2),
            }
        )

    return {
        "exp_id": exp_id,
        "model_label": "Logistic Regression Ensemble (LR + LightGBM)",
        "family": "Logistic Regression",
        "locked_cutoffs": [0.58, 0.42],
        "tracker_cv_metrics": {
            "train_macro_f1": round(float(row["train_macro_f1"]), 4),
            "val_macro_f1": round(float(row["val_macro_f1"]), 4),
            "val_macro_f1_std": round(float(row["val_macro_f1_std"]), 4),
            "medium_f1": round(float(row["medium_f1"]), 4),
            "train_val_gap": round(float(row["train_val_gap"]), 4),
            "qwk": round(float(row["qwk"]), 4),
            "severe_err_pct": round(float(row["severe_err_rate"]) * 100.0, 2),
        },
        "pooled_oof_at_locked_cutoffs": {
            "macro_f1": round(detailed["macro_f1"], 4),
            "accuracy": round(detailed["accuracy"], 4),
            "qwk": round(detailed["qwk"], 4),
            "severe_err_pct": round(detailed["severe_err_rate"] * 100.0, 2),
            "per_class": detailed["per_class"],
            "confusion_matrix": detailed["confusion_matrix"],
        },
        "per_fold_locked_cutoffs": per_fold_val,
        "historical_held_out_test": load_historical_lr_ensemble_test_benchmark(),
    }


def export_pipeline_summary(
    summary: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """Write verified pipeline metrics and dataset counts to JSON."""
    target = Path(out_path) if out_path is not None else OUTPUTS_DIR / "pipeline_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target


if __name__ == "__main__":
    from src.pipeline_6step.step01_data_collection import load_training_dataset
    from src.pipeline_6step.step03_feature_engineering import (
        load_cached_embeddings,
        load_or_extract_domain_features,
    )
    from src.pipeline_6step.step04_dataset_splitting import load_locked_cv_splits

    df_tr, _ = load_training_dataset(load_bge=False, extract_numeric=False)
    dom_df, _, _ = load_or_extract_domain_features(include_interactions=True)
    embs, _ = load_cached_embeddings(("bge", "qwen3"))
    folds, _, _ = load_locked_cv_splits(df_tr)

    demo_res = run_leakfree_cv_experiment(
        train_df=df_tr,
        dom_df=dom_df,
        folds=folds,
        model_name="lr_ordinal",
        embeddings=embs,
        use_tfidf=False,
        fast_demo=True,
    )
    print(json.dumps(demo_res, indent=2))
