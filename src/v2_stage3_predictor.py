"""Reusable inference wrapper for the saved Stage 3 Champion Model Bundle.

Loads ``artifacts/v2_stage3_final_model/`` (preprocessors + Calibrated LinearSVC +
3-seed PyTorch MLP + locked Platt calibrators + non-negative Simplex weights +
locked ordinal cutoffs (0.48, 0.50)) with zero LightGBM dependency (no macOS dual-libomp conflict).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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


class LowVarOrdinalMLP(nn.Module):
    def __init__(self, input_dim: int, in_drop: float = 0.20, h1_drop: float = 0.45, h2_drop: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(h1_drop),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(h2_drop),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Stage3DifficultyPredictor:
    """Deployable 3-class algorithmic difficulty predictor (Easy / Medium / Hard)."""

    def __init__(
        self,
        config: dict[str, Any],
        sk_bundle: dict[str, Any],
        mlp_models: list[LowVarOrdinalMLP],
        device: torch.device,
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

        dev = torch.device(device) if device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(bdir / "mlp_3seed_weights.pt", map_location="cpu", weights_only=True)
        in_dim = int(ckpt["input_dim"])
        models: list[LowVarOrdinalMLP] = []
        for sd in ckpt["state_dicts"]:
            m = LowVarOrdinalMLP(
                input_dim=in_dim,
                in_drop=float(ckpt["in_drop"]),
                h1_drop=float(ckpt["h1_drop"]),
                h2_drop=float(ckpt["h2_drop"]),
            )
            m.load_state_dict(sd)
            m.to(dev).eval()
            models.append(m)
        return cls(cfg, sk_bundle, models, dev)

    @torch.no_grad()
    def _predict_mlp(self, X_mlp: np.ndarray, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        acc = np.zeros((len(X_mlp), 2), dtype=np.float64)
        n = len(X_mlp)
        for m in self.mlp_models:
            chunks = []
            for i in range(0, n, batch_size):
                xb = torch.from_numpy(X_mlp[i : i + batch_size]).to(device=self.device, dtype=torch.float32)
                chunks.append(torch.sigmoid(m(xb)).cpu().numpy())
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
