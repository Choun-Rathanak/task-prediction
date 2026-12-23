"""Reusable inference wrapper for the saved Stage 3 Champion Model Bundle.

Loads ``artifacts/v2_stage3_final_model/`` (preprocessors + Calibrated LinearSVC +
3-seed TensorFlow/Keras MLP + locked Platt calibrators + non-negative Simplex weights +
locked ordinal cutoffs (0.50, 0.48)) with zero LightGBM dependency.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import sparse
from scipy.special import expit, logit

from src.v2_cv_harness import (
    ARTIFACTS_DIR,
    ID_TO_CLASS_NAME,
    combine_ordinal_probas,
    enforce_ordinal_monotonicity,
    predict_ordinal_cutoffs,
)
from src.v2_features import (
    V2_ALL_LOG1P_FEATURES,
    V2_DOMAIN_FEATURES,
    V2_STEP5_INTERACTION_FEATURES,
    clean_text_for_tfidf,
    extract_v2_domain_features,
)

DEFAULT_BUNDLE_DIR = ARTIFACTS_DIR / "v2_stage3_final_model"
EPS = 1e-6


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def _compute_40_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    base = extract_v2_domain_features(df)
    out = base[list(V2_DOMAIN_FEATURES)].astype(np.float64).copy()
    out["inter_constraint_graph_tree"] = out["max_constraint_log10"] * out["algo_graph_tree"]
    out["inter_constraint_dp_prob"] = out["max_constraint_log10"] * out["algo_dp_prob"]
    out["inter_constraint_queries_ds"] = out["max_constraint_log10"] * out["algo_queries_ds"]
    out["math_symbol_density"] = (
        out["count_le"] + out["count_ge"] + out["count_lt"] + out["count_gt"] + out["count_caret"]
    ) / np.maximum(out["desc_word_count"], 1.0)
    out["io_char_ratio"] = np.log1p(np.maximum(out["avg_input_chars"], 0.0)) - np.log1p(
        np.maximum(out["avg_output_chars"], 0.0)
    )
    out["has_any_mod"] = np.maximum(out["has_mod_1e9_7"], out["has_mod_998244353"])
    cols = list(V2_DOMAIN_FEATURES) + list(V2_STEP5_INTERACTION_FEATURES)
    return out[cols]


def get_tf_device(prefer_gpu: bool = True) -> str:
    """Return ``'GPU'`` when TensorFlow detects a physical GPU, otherwise ``'CPU'``."""
    if prefer_gpu and tf.config.list_physical_devices("GPU"):
        return "GPU"
    return "CPU"


def build_low_var_ordinal_mlp(
    input_dim: int,
    in_drop: float = 0.20,
    h1_drop: float = 0.45,
    h2_drop: float = 0.45,
) -> tf.keras.Model:
    """Build the 2-threshold ordinal MLP (input_dim -> 192 -> 64 -> 2) in TensorFlow/Keras."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), dtype="float32"),
            tf.keras.layers.Dropout(in_drop),
            tf.keras.layers.Dense(192),
            tf.keras.layers.LayerNormalization(epsilon=1e-5),
            tf.keras.layers.Activation("silu"),
            tf.keras.layers.Dropout(h1_drop),
            tf.keras.layers.Dense(64),
            tf.keras.layers.LayerNormalization(epsilon=1e-5),
            tf.keras.layers.Activation("silu"),
            tf.keras.layers.Dropout(h2_drop),
            tf.keras.layers.Dense(2),
        ],
        name="low_var_ordinal_mlp",
    )


LowVarOrdinalMLP = build_low_var_ordinal_mlp


class Stage3DifficultyPredictor:
    """Deployable 3-class algorithmic difficulty predictor (Easy / Medium / Hard)."""

    def __init__(
        self,
        config: dict[str, Any],
        sk_bundle: dict[str, Any],
        mlp_models: list[tf.keras.Model],
        device: str,
    ) -> None:
        self.config = config
        self.sk = sk_bundle
        self.mlp_models = mlp_models
        self.device = device

    @classmethod
    def load(cls, bundle_dir: str | Path = DEFAULT_BUNDLE_DIR, device: str | None = None) -> "Stage3DifficultyPredictor":
        bdir = Path(bundle_dir)
        cfg = json.loads((bdir / "ensemble_config.json").read_text(encoding="utf-8"))
        sk_bundle = joblib.load(bdir / "preprocessors_and_svm.joblib")

        dev = device.upper() if device else get_tf_device()
        model_files = cfg.get(
            "mlp_model_files",
            ["mlp_seed_42.keras", "mlp_seed_1042.keras", "mlp_seed_2042.keras"],
        )
        models: list[tf.keras.Model] = [
            tf.keras.models.load_model(bdir / fname, compile=False) for fname in model_files
        ]
        return cls(cfg, sk_bundle, models, dev)

    def _predict_mlp(self, X_mlp: np.ndarray, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        acc = np.zeros((len(X_mlp), 2), dtype=np.float64)
        n = len(X_mlp)
        X_f = np.asarray(X_mlp, dtype=np.float32)
        tf_dev = "/CPU:0" if self.device == "CPU" else None
        for m in self.mlp_models:
            chunks = []
            for i in range(0, n, batch_size):
                xb = tf.convert_to_tensor(X_f[i : i + batch_size], dtype=tf.float32)
                if tf_dev is not None:
                    with tf.device(tf_dev):
                        logits = m(xb, training=False)
                else:
                    logits = m(xb, training=False)
                chunks.append(tf.nn.sigmoid(logits).numpy())
            acc += np.vstack(chunks).astype(np.float64) / len(self.mlp_models)
        return enforce_ordinal_monotonicity(acc[:, 0], acc[:, 1])

    def predict_from_embeddings(
        self,
        df: pd.DataFrame,
        X_gte: np.ndarray,
        X_qwen: np.ndarray,
        X_bge: np.ndarray,
    ) -> dict[str, Any]:
        """Predict 3-class difficulty from raw/cleaned problem DataFrame + precomputed embeddings."""
        work_df = df.copy()
        if "title_clean_v2" not in work_df.columns:
            t_col = "title_raw" if "title_raw" in work_df.columns else "title"
            work_df["title_clean_v2"] = work_df[t_col].fillna("").astype(str).map(clean_text_for_tfidf)
        if "description_clean_v2" not in work_df.columns:
            d_col = "description_raw" if "description_raw" in work_df.columns else "description"
            work_df["description_clean_v2"] = work_df[d_col].fillna("").astype(str).map(clean_text_for_tfidf)

        cols_40 = self.config["domain_columns_40"]
        if all(c in work_df.columns for c in cols_40):
            dom_40 = work_df[cols_40].astype(np.float64).copy()
        else:
            dom_40 = _compute_40_domain_features(work_df)

        X_gte_f = np.asarray(X_gte, dtype=np.float32)
        X_qwen_f = np.asarray(X_qwen, dtype=np.float32)
        X_bge_f = np.asarray(X_bge, dtype=np.float32)

        # 1. Build MLP dense features
        X_tf_full = self.sk["tf_full"].transform(work_df)
        X_svd = self.sk["svd_mlp"].transform(X_tf_full).astype(np.float32)
        Xg_p = self.sk["pca_g"].transform(X_gte_f).astype(np.float32)
        Xq_p = self.sk["pca_q"].transform(X_qwen_f).astype(np.float32)
        Xb_p = self.sk["pca_b"].transform(X_bge_f).astype(np.float32)

        dom_mlp = dom_40.copy()
        for c in [col for col in cols_40 if col in V2_ALL_LOG1P_FEATURES]:
            dom_mlp[c] = np.log1p(np.maximum(dom_mlp[c].to_numpy(dtype=np.float64), 0.0))
        D_m = self.sk["imp_mlp"].transform(dom_mlp.to_numpy(dtype=np.float32)).astype(np.float32)
        D_m = (self.sk["sc_dom"].transform(D_m) * 0.6).astype(np.float32)

        rms = self.sk["rms_stats"]
        X_mlp = np.hstack(
            [
                (Xg_p * (1.0 / rms["g"])).astype(np.float32),
                (Xq_p * (1.0 / rms["q"])).astype(np.float32),
                (Xb_p * (0.7 / rms["b"])).astype(np.float32),
                (X_svd * (0.7 / rms["s"])).astype(np.float32),
                D_m,
            ]
        ).astype(np.float32)

        # 2. Build SVM sparse features
        X_tf_pr = self.sk["tf_pruned"].transform(work_df)
        X_num = self.sk["num_pipe_40"].transform(dom_40)
        Xg_s = self.sk["norm_g"].transform(X_gte_f) * 1.0
        Xq_s = self.sk["norm_q"].transform(X_qwen_f) * 0.8
        Xb_s = self.sk["norm_b"].transform(X_bge_f) * 0.5
        X_svm = sparse.hstack(
            [X_tf_pr, sparse.csr_matrix(X_num), sparse.csr_matrix(Xg_s), sparse.csr_matrix(Xq_s), sparse.csr_matrix(Xb_s)],
            format="csr",
        )

        # 3. Base predictions
        p1_mlp, p2_mlp = self._predict_mlp(X_mlp)
        p1_svm, p2_svm = enforce_ordinal_monotonicity(
            self.sk["svm1"].predict_proba(X_svm)[:, 1],
            self.sk["svm2"].predict_proba(X_svm)[:, 1],
        )

        # 4. Locked Platt calibration + Simplex blend + monotonicity + cutoffs
        pl = self.config["platt_calibrators"]
        c1_svm, c2_svm = enforce_ordinal_monotonicity(
            expit(pl["svm"]["p1"]["a"] * _safe_logit(p1_svm) + pl["svm"]["p1"]["b"]),
            expit(pl["svm"]["p2"]["a"] * _safe_logit(p2_svm) + pl["svm"]["p2"]["b"]),
        )
        c1_mlp, c2_mlp = enforce_ordinal_monotonicity(
            expit(pl["mlp"]["p1"]["a"] * _safe_logit(p1_mlp) + pl["mlp"]["p1"]["b"]),
            expit(pl["mlp"]["p2"]["a"] * _safe_logit(p2_mlp) + pl["mlp"]["p2"]["b"]),
        )

        w1 = self.config["simplex_weights"]["w1"]
        w2 = self.config["simplex_weights"]["w2"]
        p1_ens, p2_ens = enforce_ordinal_monotonicity(
            w1["svm"] * c1_svm + w1["mlp"] * c1_mlp,
            w2["svm"] * c2_svm + w2["mlp"] * c2_mlp,
        )

        t1, t2 = float(self.config["locked_cutoffs"][0]), float(self.config["locked_cutoffs"][1])
        y_pred = predict_ordinal_cutoffs(p1_ens, p2_ens, t1, t2)
        probs_3c = combine_ordinal_probas(p1_ens, p2_ens).astype(np.float32)

        return {
            "y_pred": y_pred,
            "class_names": [ID_TO_CLASS_NAME[int(v)] for v in y_pred],
            "p1": p1_ens.astype(np.float32),
            "p2": p2_ens.astype(np.float32),
            "probs_3class": probs_3c,
        }
