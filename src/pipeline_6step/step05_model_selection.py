"""STEP 05 — Model Selection: reusable model factory, ordinal wrapper & verified CV benchmark loader.

Supports all candidate model families explored in this repository:
- ``lr_multiclass``: Balanced 3-class Logistic Regression baseline
- ``lr_ordinal``: Frank & Hall 2-Threshold Ordinal Logistic Regression
- ``svm_ordinal``: Calibrated 2-Threshold Ordinal LinearSVC
- ``lgb_ordinal``: Regularized Extra-Trees 2-Threshold Ordinal LightGBM
- ``mlp_ordinal``: TensorFlow/Keras 2-Threshold Ordinal MLP (GPU when available, CPU fallback)
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC

from src.pipeline_6step.config import (
    CLASS_LABELS,
    CLASS_NAMES,
    RANDOM_SEED,
    V1_FINAL_TEST_JSON,
    V2_STAGE3_TEST_JSON,
    V2_TRACKER_CSV,
    ensure_repo_on_path,
    get_tf_device,
)

ensure_repo_on_path()
from src.v2_cv_harness import (  # noqa: E402
    combine_ordinal_probas,
    compute_3class_metrics,
    enforce_ordinal_monotonicity,
    predict_ordinal_cutoffs,
)


# ---------------------------------------------------------------------------
# 1. Reusable 2-Threshold Frank & Hall Ordinal Wrapper (p1=P(y>=1), p2=P(y>=2))
# ---------------------------------------------------------------------------
class OrdinalTwoThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Wrap any binary classifier into a 3-class Frank & Hall ordinal classifier.

    Trains two binary sub-models:
    - ``clf_ge1_`` predicts ``p1 = P(y >= 1)`` (Medium or Hard vs. Easy)
    - ``clf_ge2_`` predicts ``p2 = P(y >= 2)`` (Hard vs. Easy or Medium)
    Enforces ``0 <= p2 <= p1 <= 1`` via L2-optimal isotonic projection.
    """

    def __init__(
        self,
        base_estimator: BaseEstimator,
        t1: float = 0.50,
        t2: float = 0.50,
    ) -> None:
        self.base_estimator = base_estimator
        self.t1 = t1
        self.t2 = t2

    def fit(self, X: Any, y: np.ndarray) -> "OrdinalTwoThresholdClassifier":
        y_arr = np.asarray(y, dtype=int)
        y_ge1 = (y_arr >= 1).astype(int)
        y_ge2 = (y_arr >= 2).astype(int)

        self.clf_ge1_ = clone(self.base_estimator).fit(X, y_ge1)
        self.clf_ge2_ = clone(self.base_estimator).fit(X, y_ge2)
        self.classes_ = np.array(CLASS_LABELS, dtype=int)
        return self

    def predict_cumulative(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        p1_raw = self.clf_ge1_.predict_proba(X)[:, 1]
        p2_raw = self.clf_ge2_.predict_proba(X)[:, 1]
        return enforce_ordinal_monotonicity(p1_raw, p2_raw)

    def predict_proba(self, X: Any) -> np.ndarray:
        p1, p2 = self.predict_cumulative(X)
        return combine_ordinal_probas(p1, p2)

    def predict(
        self,
        X: Any,
        t1: float | None = None,
        t2: float | None = None,
    ) -> np.ndarray:
        p1, p2 = self.predict_cumulative(X)
        cut1 = self.t1 if t1 is None else float(t1)
        cut2 = self.t2 if t2 is None else float(t2)
        return predict_ordinal_cutoffs(p1, p2, cut1, cut2)


# ---------------------------------------------------------------------------
# 2. Compact TensorFlow/Keras 2-Threshold Ordinal MLP (GPU / CPU fallback)
# ---------------------------------------------------------------------------
class TensorFlowOrdinalMLPClassifier:
    """Regularized 2-threshold ordinal MLP matching the repo's LayerNorm + SiLU design.

    Built with TensorFlow/Keras (runs on GPU when available and falls back to CPU).
    Uses an internal 15% stratified validation split strictly inside ``fit()`` for
    early stopping so outer CV folds remain 100% leak-free.
    """

    def __init__(
        self,
        hidden_dims: tuple[int, int] = (128, 64),
        in_dropout: float = 0.15,
        dropout: float = 0.40,
        lr: float = 1e-3,
        weight_decay: float = 2e-2,
        label_smoothing: float = 0.05,
        batch_size: int = 256,
        max_epochs: int = 25,
        patience: int = 5,
        t1: float = 0.50,
        t2: float = 0.50,
        random_state: int = RANDOM_SEED,
        device: str | None = None,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.in_dropout = in_dropout
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.t1 = t1
        self.t2 = t2
        self.random_state = random_state
        self.device_name = device.upper() if device else get_tf_device()
        self.net_: Any = None
        self.best_epoch_: int = 0

    def _build_net(self, input_dim: int) -> Any:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        h1, h2 = self.hidden_dims
        return tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(input_dim,), dtype="float32"),
                tf.keras.layers.Dropout(self.in_dropout),
                tf.keras.layers.Dense(h1),
                tf.keras.layers.LayerNormalization(epsilon=1e-5),
                tf.keras.layers.Activation("silu"),
                tf.keras.layers.Dropout(self.dropout),
                tf.keras.layers.Dense(h2),
                tf.keras.layers.LayerNormalization(epsilon=1e-5),
                tf.keras.layers.Activation("silu"),
                tf.keras.layers.Dropout(self.dropout),
                tf.keras.layers.Dense(2),
            ],
            name="tf_ordinal_mlp",
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TensorFlowOrdinalMLPClassifier":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.random_state)
        np.random.seed(self.random_state)

        X_f = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        y_ord = np.column_stack([(y_arr >= 1).astype(np.float32), (y_arr >= 2).astype(np.float32)])

        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=self.random_state)
        tr_sub, es_sub = next(splitter.split(np.zeros(len(y_arr)), y_arr))

        y_tr_smooth = (y_ord[tr_sub] * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing).astype(np.float32)

        net = self._build_net(X_f.shape[1])
        net.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=self.lr, weight_decay=self.weight_decay),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        )
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            min_delta=1e-4,
            patience=self.patience,
            restore_best_weights=True,
        )

        tf_dev = "/CPU:0" if self.device_name == "CPU" else None
        if tf_dev is not None:
            with tf.device(tf_dev):
                history = net.fit(
                    X_f[tr_sub],
                    y_tr_smooth,
                    validation_data=(X_f[es_sub], y_ord[es_sub]),
                    batch_size=self.batch_size,
                    epochs=self.max_epochs,
                    shuffle=True,
                    callbacks=[early_stop],
                    verbose=0,
                )
        else:
            history = net.fit(
                X_f[tr_sub],
                y_tr_smooth,
                validation_data=(X_f[es_sub], y_ord[es_sub]),
                batch_size=self.batch_size,
                epochs=self.max_epochs,
                shuffle=True,
                callbacks=[early_stop],
                verbose=0,
            )

        val_losses = history.history.get("val_loss", [])
        self.best_epoch_ = int(np.argmin(val_losses)) + 1 if val_losses else 1
        self.net_ = net
        return self

    def predict_cumulative(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        if self.net_ is None:
            raise RuntimeError("TensorFlowOrdinalMLPClassifier must be fit before calling predict.")
        X_f = np.asarray(X, dtype=np.float32)
        chunks: list[np.ndarray] = []
        tf_dev = "/CPU:0" if self.device_name == "CPU" else None
        for i in range(0, len(X_f), 1024):
            xb = tf.convert_to_tensor(X_f[i : i + 1024], dtype=tf.float32)
            if tf_dev is not None:
                with tf.device(tf_dev):
                    logits = self.net_(xb, training=False)
            else:
                logits = self.net_(xb, training=False)
            chunks.append(tf.nn.sigmoid(logits).numpy())
        out = np.vstack(chunks)
        return enforce_ordinal_monotonicity(out[:, 0], out[:, 1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1, p2 = self.predict_cumulative(X)
        return combine_ordinal_probas(p1, p2)

    def predict(
        self,
        X: np.ndarray,
        t1: float | None = None,
        t2: float | None = None,
    ) -> np.ndarray:
        p1, p2 = self.predict_cumulative(X)
        cut1 = self.t1 if t1 is None else float(t1)
        cut2 = self.t2 if t2 is None else float(t2)
        return predict_ordinal_cutoffs(p1, p2, cut1, cut2)


# ---------------------------------------------------------------------------
# 3. Unified Model Factory & Detailed Metrics
# ---------------------------------------------------------------------------
SUPPORTED_MODELS: tuple[str, ...] = (
    "lr_multiclass",
    "lr_ordinal",
    "svm_ordinal",
    "lgb_ordinal",
    "mlp_ordinal",
)


def _make_logistic_regression(
    C: float = 0.30,
    max_iter: int = 1000,
    class_weight: str | dict | None = None,
    random_state: int = RANDOM_SEED,
    **extra: Any,
) -> LogisticRegression:
    """Create a LogisticRegression compatible with both scikit-learn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {
        "max_iter": max_iter,
        "class_weight": class_weight,
        "random_state": random_state,
        **extra,
    }
    if "alpha" in params and "alpha" not in kwargs:
        kwargs["alpha"] = 1.0 / float(C)
    elif "C" not in kwargs:
        kwargs["C"] = float(C)
    return LogisticRegression(**kwargs)


def create_model(
    model_name: str,
    random_state: int = RANDOM_SEED,
    device: str | None = None,
    **overrides: Any,
) -> Any:
    """Instantiate one of the candidate 3-class or 2-threshold ordinal models."""
    if model_name == "lr_multiclass":
        c_val = float(overrides.pop("C", 0.30))
        return _make_logistic_regression(
            C=c_val, class_weight="balanced", random_state=random_state, **overrides
        )

    if model_name == "lr_ordinal":
        c_val = float(overrides.pop("C", 0.30))
        return OrdinalTwoThresholdClassifier(
            _make_logistic_regression(C=c_val, random_state=random_state, **overrides)
        )

    if model_name == "svm_ordinal":
        c_val = float(overrides.pop("C", 0.06))
        cv_cal = int(overrides.pop("cv", 3))
        base_svc = LinearSVC(C=c_val, dual=False, max_iter=2000, random_state=random_state)
        calibrated = CalibratedClassifierCV(base_svc, cv=cv_cal, method="sigmoid")
        return OrdinalTwoThresholdClassifier(calibrated)

    if model_name == "lgb_ordinal":
        import lightgbm as lgb

        params = dict(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=12,
            max_depth=4,
            min_child_samples=120,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.25,
            reg_alpha=5.0,
            reg_lambda=35.0,
            extra_trees=True,
            path_smooth=20.0,
            random_state=random_state,
            n_jobs=1,  # avoids macOS dual-libomp conflict when torch is also imported
            verbose=-1,
        )
        params.update(overrides)
        return OrdinalTwoThresholdClassifier(lgb.LGBMClassifier(**params))

    if model_name == "mlp_ordinal":
        return TensorFlowOrdinalMLPClassifier(random_state=random_state, device=device, **overrides)

    raise ValueError(f"Unknown model_name={model_name!r}. Supported: {SUPPORTED_MODELS}")


def compute_detailed_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute core 3-class metrics plus per-class Precision/Recall/F1 and confusion matrix."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    core = compute_3class_metrics(yt, yp)
    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=CLASS_LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=CLASS_LABELS)
    per_class = {
        CLASS_NAMES[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(3)
    }
    return {
        **core,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# 4. Verified Experiment Tracker Loader (2-Model Head-to-Head CV Comparison)
# ---------------------------------------------------------------------------
CURATED_CV_BENCHMARKS: list[tuple[str, str, str]] = [
    ("v2_base_ensemble_ordinal", "Logistic Regression Ensemble (LR + LightGBM)", "Logistic Regression"),
    ("v2_opt2_gte15b_ens_simplex", "Linear SVM Ensemble (Linear SVM + MLP)", "Linear SVM"),
]


def load_verified_experiment_tracker() -> pd.DataFrame:
    """Load the full repository 5-fold CV experiment tracker from disk."""
    if not V2_TRACKER_CSV.exists():
        raise FileNotFoundError(f"Tracker CSV not found: {V2_TRACKER_CSV}")
    return pd.read_csv(V2_TRACKER_CSV)


def get_curated_model_comparison() -> pd.DataFrame:
    """Return a clean, verified 5-fold CV comparison table across model families.

    Strictly excludes one-time held-out test rows (``*final_test*``) so model
    selection is based exclusively on leak-free 5-fold CV.
    """
    tracker = load_verified_experiment_tracker()
    cv_only = tracker[~tracker["exp_id"].str.contains("final_test", case=False, na=False)].copy()
    by_id = cv_only.set_index("exp_id")

    rows: list[dict[str, Any]] = []
    for exp_id, display_name, family in CURATED_CV_BENCHMARKS:
        if exp_id not in by_id.index:
            continue
        r = by_id.loc[exp_id]
        rows.append(
            {
                "exp_id": exp_id,
                "model_label": display_name,
                "family": family,
                "branch": str(r["branch"]),
                "train_macro_f1": round(float(r["train_macro_f1"]), 4),
                "val_macro_f1": round(float(r["val_macro_f1"]), 4),
                "val_macro_f1_std": round(float(r["val_macro_f1_std"]), 4),
                "medium_f1": round(float(r["medium_f1"]), 4),
                "train_val_gap": round(float(r["train_val_gap"]), 4),
                "qwk": round(float(r["qwk"]), 4),
                "severe_err_pct": round(float(r["severe_err_rate"]) * 100.0, 2),
                "decision": str(r["decision"]),
            }
        )
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=True).reset_index(drop=True)


def load_historical_test_benchmark() -> dict[str, Any] | None:
    """Load the previously logged one-time held-out test result for Linear SVM Ensemble (strictly read-only)."""
    if not V2_STAGE3_TEST_JSON.exists():
        return None
    raw = json.loads(V2_STAGE3_TEST_JSON.read_text(encoding="utf-8"))
    return {
        "note": "Historical read-only one-time held-out test benchmark (never used for tuning).",
        "model_label": "Linear SVM Ensemble (Linear SVM + MLP)",
        "exp_id": raw["exp_id"],
        "locked_cutoffs": raw["locked_cutoffs"],
        "metrics_cv_val_stage3": raw["metrics_cv_val_stage3"],
        "metrics_held_out_test": raw["metrics_held_out_test"],
        "per_class_test": raw["per_class_test"],
        "confusion_matrix_test": raw["confusion_matrix_test"],
    }


def load_historical_lr_ensemble_test_benchmark() -> dict[str, Any] | None:
    """Load the previously logged one-time held-out test result for Logistic Regression Ensemble (strictly read-only)."""
    if not V1_FINAL_TEST_JSON.exists():
        return None
    raw = json.loads(V1_FINAL_TEST_JSON.read_text(encoding="utf-8"))
    ens = raw["section3_model_comparison"]["final_locked_ensemble"]
    tf = ens["test_full_2494"]
    return {
        "note": "Historical read-only one-time held-out test benchmark (never used for tuning).",
        "model_label": "Logistic Regression Ensemble (LR + LightGBM)",
        "exp_id": "v2_base_ensemble_ordinal",
        "locked_cutoffs": [0.58, 0.42],
        "metrics_cv_val_v1": {
            "macro_f1": round(float(ens["val_oof_macro_f1"]), 6),
        },
        "metrics_held_out_test": {
            "macro_f1": float(tf["macro_f1"]),
            "medium_f1": float(tf["medium_f1"]),
            "qwk": float(tf["qwk"]),
            "severe_err_rate": float(tf["severe_2_pct_of_all"]) / 100.0,
            "accuracy": float(tf["accuracy"]),
        },
        "per_class_test": tf["per_class"],
        "confusion_matrix_test": tf["confusion_matrix"],
    }


if __name__ == "__main__":
    comp = get_curated_model_comparison()
    print("=== Verified 5-Fold CV Candidate Comparison (v2_experiment_tracker.csv) ===")
    print(comp.to_string(index=False))
    print("\nDetected TensorFlow device:", get_tf_device())
