"""Branch B (Part 2) — Strict Leave-One-Out (LOO) Centroid + kNN Enhanced GBDT.

Key guardrails implemented:
- Strictly reuses locked 5-fold CV (``artifacts/v2_cv_folds.npy``); zero touches of ``taco_test.csv``.
- ZERO OOF Ridge/Linear/MLP predictions inside Branch B trees (stacking stays strictly in Meta).
- Strict Leave-One-Out (LOO) computation on each training fold so NO training sample ever sees
  itself in its own class centroid or kNN difficulty neighborhood (verified by assertions).
- Validation fold queries strictly against the fold's training embeddings & labels.
- Combines 40 raw domain features + LOO geometric features (centroids + multi-scale kNN stats
  in ``gte-Qwen2-1.5B``, ``Qwen3-0.6B``, and ``BGE-base`` spaces) into two regularized LightGBM
  models (ordinal 2-logit + multiclass 3-logit), exporting raw margin logits.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
TASK_PREDICTION_ROOT = EXPERIMENT_ROOT.parent
if str(TASK_PREDICTION_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_PREDICTION_ROOT))

from experiment.shared.data import (  # noqa: E402
    N_SPLITS,
    RANDOM_SEED,
    load_cached_embeddings,
    load_experiment_training_bundle,
)
from experiment.shared.metrics_and_calibration import (  # noqa: E402
    nested_cv_evaluate_probs,
    ordinal_logits_to_probs,
    predict_ordinal_cutoffs,
    softmax_logits_to_probs,
)
from experiment.shared.schema import BranchOOFArtifact, save_oof_artifact  # noqa: E402

OUT_DIR = EXPERIMENT_ROOT / "branch_b_embeddings" / "outputs"


def compute_exact_loo_centroid_features(
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    E_va: np.ndarray,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Exact vectorized LOO cosine similarity to Easy/Medium/Hard centroids + margins.

    For a training point i with label y_i = c, the LOO class-c centroid is:
        mu_{c, -i} = (S_c - E_tr[i]) / ||S_c - E_tr[i]||
    so cos(E_tr[i], mu_{c, -i}) = (E_tr[i] . S_c - 1) / sqrt(||S_c||^2 - 2*(E_tr[i] . S_c) + 1).
    No training point ever contributes to its own centroid similarity.
    """
    n_tr = len(y_tr)
    n_va = len(E_va)
    tr_sims = np.zeros((n_tr, 3), dtype=np.float32)
    va_sims = np.zeros((n_va, 3), dtype=np.float32)

    for c in (0, 1, 2):
        mask_c = y_tr == c
        S_c = E_tr[mask_c].sum(axis=0, dtype=np.float64)
        norm_S_sq = float(np.dot(S_c, S_c))
        norm_S = max(np.sqrt(norm_S_sq), 1e-12)

        dots_tr = (E_tr @ S_c.astype(np.float32)).astype(np.float64)
        # Non-member points use exact class centroid
        sim_tr = dots_tr / norm_S
        # Member points subtract self (exact LOO)
        loo_num = dots_tr[mask_c] - 1.0
        loo_den = np.sqrt(np.maximum(norm_S_sq - 2.0 * dots_tr[mask_c] + 1.0, 1e-12))
        sim_tr[mask_c] = loo_num / loo_den
        tr_sims[:, c] = sim_tr.astype(np.float32)

        dots_va = (E_va @ S_c.astype(np.float32)).astype(np.float64)
        va_sims[:, c] = (dots_va / norm_S).astype(np.float32)

    # Pairwise centroid margins (ordinal direction cues)
    def add_margins(s: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                s,
                s[:, 2] - s[:, 0],          # Hard - Easy contrast
                s[:, 1] - s[:, 0],          # Med - Easy contrast
                s[:, 2] - s[:, 1],          # Hard - Med contrast
                s[:, 1] - 0.5 * (s[:, 0] + s[:, 2]),  # Medium peakiness
            ]
        ).astype(np.float32)

    names = [
        f"{prefix}_cent_easy",
        f"{prefix}_cent_med",
        f"{prefix}_cent_hard",
        f"{prefix}_cent_h_minus_e",
        f"{prefix}_cent_m_minus_e",
        f"{prefix}_cent_h_minus_m",
        f"{prefix}_cent_med_peak",
    ]
    return add_margins(tr_sims), add_margins(va_sims), names


def compute_exact_loo_knn_features(
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    E_query: np.ndarray,
    is_train_loo: bool,
    ks: tuple[int, ...] = (15, 50),
    tau: float = 0.05,
    chunk_size: int = 1024,
    prefix: str = "emb",
) -> tuple[np.ndarray, list[str]]:
    """Chunked exact cosine kNN difficulty neighborhood stats with strict self-masking when is_train_loo=True."""
    n_q = len(E_query)
    max_k = max(ks)
    y_tr_f = y_tr.astype(np.float32)
    y_tr_oh = np.eye(3, dtype=np.float32)[y_tr]

    n_feats = len(ks) * 6 + 1  # per k: p_easy, p_med, p_hard, mean_y, std_y, mean_sim + max_sim
    out = np.zeros((n_q, n_feats), dtype=np.float32)

    E_tr_T = E_tr.T  # (D, N_tr)
    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        sim = E_query[start:end] @ E_tr_T  # (B, N_tr) float32
        if is_train_loo:
            row_idx = np.arange(end - start)
            col_idx = np.arange(start, end)
            sim[row_idx, col_idx] = -1e9  # STRICT LOO: sample can never be its own neighbor

        # Partition top max_k neighbors in O(N_tr) per row
        top_idx = np.argpartition(sim, -max_k, axis=1)[:, -max_k:]
        top_sim = np.take_along_axis(sim, top_idx, axis=1)
        # Sort the top max_k descending so nested slices [:k] are exact
        ord_in_top = np.argsort(-top_sim, axis=1)
        top_idx = np.take_along_axis(top_idx, ord_in_top, axis=1)
        top_sim = np.take_along_axis(top_sim, ord_in_top, axis=1)

        if is_train_loo:
            # Explicit anti-leakage assertion: no row ever matches its own index
            self_cols = np.arange(start, end)[:, None]
            assert not (top_idx == self_cols).any(), "LOO kNN leakage detected: self-index appeared in neighbors!"

        col_ptr = 0
        out[start:end, col_ptr] = top_sim[:, 0]
        col_ptr += 1

        for k in ks:
            idx_k = top_idx[:, :k]
            sim_k = top_sim[:, :k]
            # Numerically stable softmax weights over cosine similarity
            logits_w = (sim_k - sim_k[:, :1]) / tau
            w = np.exp(np.clip(logits_w, -30.0, 0.0))
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

            p_cls = np.einsum("bk,bkc->bc", w, y_tr_oh[idx_k])  # (B, 3)
            y_nbr = y_tr_f[idx_k]  # (B, k)
            mean_y = np.sum(w * y_nbr, axis=1)
            var_y = np.sum(w * (y_nbr - mean_y[:, None]) ** 2, axis=1)
            std_y = np.sqrt(np.maximum(var_y, 0.0))
            mean_sim = sim_k.mean(axis=1)

            out[start:end, col_ptr : col_ptr + 3] = p_cls
            out[start:end, col_ptr + 3] = mean_y
            out[start:end, col_ptr + 4] = std_y
            out[start:end, col_ptr + 5] = mean_sim
            col_ptr += 6

    names = [f"{prefix}_knn_max_sim"]
    for k in ks:
        names.extend(
            [
                f"{prefix}_knn{k}_p_easy",
                f"{prefix}_knn{k}_p_med",
                f"{prefix}_knn{k}_p_hard",
                f"{prefix}_knn{k}_mean_y",
                f"{prefix}_knn{k}_std_y",
                f"{prefix}_knn{k}_mean_sim",
            ]
        )
    return out, names


def build_fold_tabular_matrix(
    X_dom_raw: np.ndarray,
    dom_names: list[str],
    embs: dict[str, np.ndarray],
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    tr_blocks = [X_dom_raw[tr_idx]]
    va_blocks = [X_dom_raw[va_idx]]
    names = list(dom_names)

    y_tr = y[tr_idx]

    # Exact LOO centroids for all 3 embedding spaces
    for emb_name in ("gte_qwen2_15b", "qwen3_06b", "bge_base"):
        E_tr = embs[emb_name][tr_idx]
        E_va = embs[emb_name][va_idx]
        c_tr, c_va, c_names = compute_exact_loo_centroid_features(E_tr, y_tr, E_va, prefix=emb_name)
        tr_blocks.append(c_tr)
        va_blocks.append(c_va)
        names.extend(c_names)

    # Exact LOO multi-scale kNN stats for top 2 LLM embedding spaces
    for emb_name in ("gte_qwen2_15b", "qwen3_06b"):
        E_tr = embs[emb_name][tr_idx]
        E_va = embs[emb_name][va_idx]
        k_tr, k_names = compute_exact_loo_knn_features(
            E_tr, y_tr, E_tr, is_train_loo=True, ks=(15, 50), tau=0.05, prefix=emb_name
        )
        k_va, _ = compute_exact_loo_knn_features(
            E_tr, y_tr, E_va, is_train_loo=False, ks=(15, 50), tau=0.05, prefix=emb_name
        )
        tr_blocks.append(k_tr)
        va_blocks.append(k_va)
        names.extend(k_names)

    return np.hstack(tr_blocks).astype(np.float32), np.hstack(va_blocks).astype(np.float32), names


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_experiment_training_bundle(include_interactions=True)
    y = bundle["y"]
    folds = bundle["folds"]
    X_dom_raw = bundle["X_domain_raw"]
    dom_names = bundle["feature_cols"]
    n = len(y)

    embs = load_cached_embeddings(
        names=("gte_qwen2_15b", "qwen3_06b", "bge_base"),
        expected_pid_sha256=bundle["problem_id_sha256"],
        l2_norm=True,
    )

    oof_ord_logits = np.zeros((n, 2), dtype=np.float32)
    oof_sm_logits = np.zeros((n, 3), dtype=np.float32)
    tr_f1_ord, tr_f1_sm = [], []
    feat_importances_ord = None
    feat_names_all: list[str] = []

    base_params = dict(
        n_estimators=1500,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=5,
        min_child_samples=80,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.65,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )

    for k in range(N_SPLITS):
        tf = time.perf_counter()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        y_tr = y[tr_idx]

        X_tr, X_va, feat_names_all = build_fold_tabular_matrix(X_dom_raw, dom_names, embs, y, tr_idx, va_idx)

        # Strict 15% inner stratified early stopping inside fold's training split
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED + k)
        sub_tr, sub_es = next(sss.split(np.zeros(len(y_tr)), y_tr))

        # 1. Ordinal 2-threshold LightGBM (raw margin logits)
        tr_z = np.zeros((len(tr_idx), 2), dtype=np.float32)
        va_z = np.zeros((len(va_idx), 2), dtype=np.float32)
        fold_imp = np.zeros(X_tr.shape[1], dtype=np.float64)
        for j, thr in enumerate([1, 2]):
            clf = lgb.LGBMClassifier(objective="binary", **{**base_params, "random_state": RANDOM_SEED + k * 10 + j})
            clf.fit(
                X_tr[sub_tr],
                (y_tr[sub_tr] >= thr).astype(np.int32),
                eval_set=[(X_tr[sub_es], (y_tr[sub_es] >= thr).astype(np.int32))],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            tr_z[:, j] = clf.predict(X_tr, raw_score=True).astype(np.float32)
            va_z[:, j] = clf.predict(X_va, raw_score=True).astype(np.float32)
            fold_imp += clf.booster_.feature_importance(importance_type="gain")
        oof_ord_logits[va_idx] = va_z
        p_ge_tr, _, _ = ordinal_logits_to_probs(tr_z)
        tr_f1_ord.append(float(f1_score(y_tr, predict_ordinal_cutoffs(p_ge_tr, 0.5, 0.5), average="macro")))
        feat_importances_ord = fold_imp if feat_importances_ord is None else (feat_importances_ord + fold_imp)

        # 2. 3-Class Softmax LightGBM (raw margin logits)
        clf_sm = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, **{**base_params, "random_state": RANDOM_SEED + k * 10 + 5}
        )
        clf_sm.fit(
            X_tr[sub_tr],
            y_tr[sub_tr],
            eval_set=[(X_tr[sub_es], y_tr[sub_es])],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_sm_logits[va_idx] = clf_sm.predict(X_va, raw_score=True).astype(np.float32)
        tr_sm_z = clf_sm.predict(X_tr, raw_score=True)
        tr_f1_sm.append(float(f1_score(y_tr, tr_sm_z.argmax(axis=1), average="macro")))

        print(f"[Branch B LOO-kNN GBDT | Fold {k}] n_feats={X_tr.shape[1]} in {time.perf_counter()-tf:.1f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    top_imp_idx = np.argsort(-feat_importances_ord)[:20]
    top_features = [
        {"feature": feat_names_all[i], "gain": round(float(feat_importances_ord[i] / N_SPLITS), 2)}
        for i in top_imp_idx
    ]

    summary = {}

    # Save Ordinal LOO-kNN LightGBM
    p_ge_1, p3_1, viol_1 = ordinal_logits_to_probs(oof_ord_logits)
    ev_1 = nested_cv_evaluate_probs(p3_1, p_ge_1, y, folds)
    meta_1 = {
        "model_id": "branch_b_loo_knn_lgb_ordinal",
        "n_features": len(feat_names_all),
        "strict_loo_verified": True,
        "uses_oof_linear_scores": False,
        "raw_mono_viol_pct": round(viol_1, 4),
        "train_macro_f1": round(float(np.mean(tr_f1_ord)), 5),
        "top_20_gain_features": top_features,
        "nested_cv": ev_1,
    }
    save_oof_artifact(
        OUT_DIR / "branch_b_loo_knn_lgb_ordinal_oof.npz",
        BranchOOFArtifact(
            model_id="branch_b_loo_knn_lgb_ordinal",
            branch="branch_b",
            head_type="ordinal_2logit",
            oof_logits=oof_ord_logits,
            oof_probs_3class=p3_1.astype(np.float32),
            oof_p_ge=p_ge_1.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1_ord)),
            metadata=meta_1,
        ),
    )
    summary["branch_b_loo_knn_lgb_ordinal"] = meta_1

    # Save Multiclass LOO-kNN LightGBM
    p_ge_2, p3_2 = softmax_logits_to_probs(oof_sm_logits)
    ev_2 = nested_cv_evaluate_probs(p3_2, p_ge_2, y, folds)
    meta_2 = {
        "model_id": "branch_b_loo_knn_lgb_softmax",
        "n_features": len(feat_names_all),
        "strict_loo_verified": True,
        "uses_oof_linear_scores": False,
        "train_macro_f1": round(float(np.mean(tr_f1_sm)), 5),
        "nested_cv": ev_2,
    }
    save_oof_artifact(
        OUT_DIR / "branch_b_loo_knn_lgb_softmax_oof.npz",
        BranchOOFArtifact(
            model_id="branch_b_loo_knn_lgb_softmax",
            branch="branch_b",
            head_type="softmax_3logit",
            oof_logits=oof_sm_logits,
            oof_probs_3class=p3_2.astype(np.float32),
            oof_p_ge=p_ge_2.astype(np.float32),
            fold_ids=folds,
            eval_mask=np.ones(n, dtype=bool),
            y_true=y,
            train_macro_f1=float(np.mean(tr_f1_sm)),
            metadata=meta_2,
        ),
    )
    summary["branch_b_loo_knn_lgb_softmax"] = meta_2

    (OUT_DIR / "branch_b_gbdt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Branch B LOO-kNN GBDT Complete in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for mid, m in summary.items():
        ec = m["nested_cv"]["expected_cutoffs"]
        oc = m["nested_cv"]["ordinal_cutoffs"]
        cal = m["nested_cv"]["calibration"]
        print(
            f"  {mid:34s} | TrainF1={m['train_macro_f1']:.4f} | "
            f"Val(Ord)={oc['macro_f1']:.4f} (Med={oc['medium_f1']:.4f}, QWK={oc['qwk']:.4f}) | "
            f"Val(Exp)={ec['macro_f1']:.4f} (Med={ec['medium_f1']:.4f}) | NLL={cal['nll']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
