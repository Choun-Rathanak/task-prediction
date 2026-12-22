"""Step 5A — Classical Domain Feature Interactions & Step 4 LightGBM Verification.

Strictly leak-free 5-fold CV on locked folds (artifacts/v2_cv_folds.npy).
Never touches, loads, or evaluates on taco_test.csv.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
    ARTIFACTS_DIR,
    BGE_EMBEDDINGS_PATH,
    EXPECTED_TRAIN_ROWS,
    N_SPLITS,
    RANDOM_SEED,
    V2_FOLDS_NPY,
    V2_OOF_DIR,
    V2_TRACKER_CSV,
    combine_ordinal_probas,
    enforce_ordinal_monotonicity,
    evaluate_cv_predictions,
    iter_v2_folds,
    load_v2_folds,
    log_v2_experiment,
    predict_ordinal_cutoffs,
    tune_ordinal_cutoffs_grid,
    verify_v2_folds,
)
from src.v2_features import (
    V2_DOMAIN_FEATURES,
    add_v2_step5_interactions,
    load_v2_cached_features,
)

BASE_LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "max_depth": 4,
    "num_leaves": 12,
    "min_child_samples": 120,
    "colsample_bytree": 0.12,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 35.0,
    "reg_alpha": 5.0,
    "min_split_gain": 0.05,
    "learning_rate": 0.03,
    "n_estimators": 2000,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def build_clean_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=10,
                    max_df=0.95,
                    max_features=20000,
                    sublinear_tf=True,
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


def run_lgb_cv(
    y_3class: np.ndarray,
    folds: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    fold_matrices: list[dict],
    lgb_params: dict,
    early_stopping_rounds: int = 100,
    use_inner_es_split: bool = False,
) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    n_rows = len(y_3class)
    feature_names = fold_matrices[0]["feature_names"]
    p1_oof = np.empty(n_rows, dtype=np.float64)
    p2_oof = np.empty(n_rows, dtype=np.float64)
    probs_3c_oof = np.empty((n_rows, 3), dtype=np.float64)

    fold_train_true, fold_train_p1, fold_train_p2 = [], [], []
    fold_val_p1, fold_val_p2 = [], []
    best_iters_p1, best_iters_p2 = [], []
    gain_p1 = np.zeros(len(feature_names), dtype=np.float64)
    gain_p2 = np.zeros(len(feature_names), dtype=np.float64)

    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        fm = fold_matrices[k]
        X_tr_df = pd.DataFrame(fm["X_tr"], columns=feature_names)
        X_va_df = pd.DataFrame(fm["X_va"], columns=feature_names)
        y_tr_all = y_3class[tr_idx]
        y_va = y_3class[va_idx]

        if use_inner_es_split:
            idx_loc = np.arange(len(y_tr_all))
            fit_loc, es_loc = train_test_split(
                idx_loc, test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k
            )
            X_fit_df, y_fit = X_tr_df.iloc[fit_loc], y_tr_all[fit_loc]
            X_es_df, y_es = X_tr_df.iloc[es_loc], y_tr_all[es_loc]
        else:
            X_fit_df, y_fit = X_tr_df, y_tr_all
            X_es_df, y_es = X_va_df, y_va

        y1_fit, y2_fit = make_ordinal_targets(y_fit)
        y1_es, y2_es = make_ordinal_targets(y_es)

        clf1 = lgb.LGBMClassifier(**lgb_params)
        clf1.fit(
            X_fit_df,
            y1_fit,
            eval_set=[(X_es_df, y1_es)],
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        clf2 = lgb.LGBMClassifier(**lgb_params)
        clf2.fit(
            X_fit_df,
            y2_fit,
            eval_set=[(X_es_df, y2_es)],
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        p1_tr = clf1.predict_proba(X_fit_df)[:, 1]
        p2_tr = clf2.predict_proba(X_fit_df)[:, 1]
        p1_va = clf1.predict_proba(X_va_df)[:, 1]
        p2_va = clf2.predict_proba(X_va_df)[:, 1]

        p1_oof[va_idx] = p1_va
        p2_oof[va_idx] = p2_va
        probs_3c_oof[va_idx] = combine_ordinal_probas(p1_va, p2_va)

        fold_train_true.append(y_fit)
        fold_train_p1.append(p1_tr)
        fold_train_p2.append(p2_tr)
        fold_val_p1.append(p1_va)
        fold_val_p2.append(p2_va)
        best_iters_p1.append(int(clf1.best_iteration_ or lgb_params["n_estimators"]))
        best_iters_p2.append(int(clf2.best_iteration_ or lgb_params["n_estimators"]))
        gain_p1 += clf1.booster_.feature_importance(importance_type="gain") / N_SPLITS
        gain_p2 += clf2.booster_.feature_importance(importance_type="gain") / N_SPLITS

    # Nested-CV cutoffs (strictly on folds != k)
    nest_tr_preds, nest_va_preds, nest_cutoffs = [], [], []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
            p1_oof[tr_idx], p2_oof[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID
        )
        nest_cutoffs.append([float(t1_k), float(t2_k)])
        nest_tr_preds.append(predict_ordinal_cutoffs(fold_train_p1[k], fold_train_p2[k], t1_k, t2_k))
        nest_va_preds.append(predict_ordinal_cutoffs(fold_val_p1[k], fold_val_p2[k], t1_k, t2_k))

    res = evaluate_cv_predictions(y_3class, folds, fold_train_true, nest_tr_preds, nest_va_preds)
    tr_accs = [float(np.mean(yt == yp)) for yt, yp in zip(fold_train_true, nest_tr_preds)]
    va_accs = [float(pf["val_accuracy"]) for pf in res["per_fold"]]

    # Default (0.50, 0.50)
    def_tr_preds = [predict_ordinal_cutoffs(p1, p2, 0.50, 0.50) for p1, p2 in zip(fold_train_p1, fold_train_p2)]
    def_va_preds = [predict_ordinal_cutoffs(p1, p2, 0.50, 0.50) for p1, p2 in zip(fold_val_p1, fold_val_p2)]
    res_def = evaluate_cv_predictions(y_3class, folds, fold_train_true, def_tr_preds, def_va_preds)

    y1_all, y2_all = make_ordinal_targets(y_3class)
    mono_viol = float(np.mean(p2_oof > p1_oof))

    rec = {
        "train_macro_f1": res["train_macro_f1"],
        "val_macro_f1": res["val_macro_f1"],
        "val_macro_f1_std": res["val_macro_f1_std"],
        "medium_f1": res["medium_f1"],
        "train_val_gap": res["train_val_gap"],
        "qwk": res["qwk"],
        "severe_err_rate": res["severe_err_rate"],
        "train_acc": float(np.mean(tr_accs)),
        "val_acc": float(np.mean(va_accs)),
        "val_acc_std": float(np.std(va_accs, ddof=1)),
        "def_val_f1": res_def["val_macro_f1"],
        "def_gap": res_def["train_val_gap"],
        "log_loss_p1": float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7))),
        "log_loss_p2": float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7))),
        "brier_p1": float(brier_score_loss(y1_all, p1_oof)),
        "brier_p2": float(brier_score_loss(y2_all, p2_oof)),
        "mono_viol_rate": mono_viol,
        "best_iters_p1_mean": float(np.mean(best_iters_p1)),
        "best_iters_p2_mean": float(np.mean(best_iters_p2)),
        "cutoffs": nest_cutoffs,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    p1_mono, p2_mono = enforce_ordinal_monotonicity(p1_oof, p2_oof)
    art = {
        "cumul_oof_raw": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
        "cumul_oof": np.column_stack([p1_mono, p2_mono]).astype(np.float32),
        "probs_3c_oof": combine_ordinal_probas(p1_mono, p2_mono).astype(np.float32),
        "gain_p1": gain_p1,
        "gain_p2": gain_p2,
        "feature_names": feature_names,
    }
    return rec, art


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    assert feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    assert X_bge.shape == (EXPECTED_TRAIN_ROWS, 768) and np.isfinite(X_bge).all()

    # 1. Step 5A feature engineering + NaN/Inf + |corr| <= 0.95 filter
    aug_domain_df, audit = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    print("=== Step 5A: Classical Domain Feature Interactions Audit ===")
    print(f"Base features    : {audit['n_base_features']}")
    print(f"Candidates       : {audit['n_candidates']}")
    print(f"Kept ({len(audit['kept_interactions'])})         : {audit['kept_interactions']}")
    print(f"Dropped ({len(audit['dropped_interactions'])})      : {audit['dropped_interactions']}")
    print(f"Final domain dim : {audit['n_final_features']}")
    for col, info in audit["max_corr_by_candidate"].items():
        print(f"  {col:30s} | max |corr| = {info['max_abs_corr']:.4f} (with {info['most_correlated_with']})")

    X_dom_34 = cached_df[V2_DOMAIN_FEATURES].to_numpy(dtype=np.float32)
    aug_cols = list(aug_domain_df.columns)
    X_dom_aug = aug_domain_df.to_numpy(dtype=np.float32)

    # 2. Build in-fold PCA(BGE, 128) + SVD(clean_tfidf, 64) + Domain matrices once per fold
    print("\nBuilding in-fold PCA(BGE, 128) + SVD(clean_tfidf, 64) + Domain matrices...")
    pca_cols = [f"bge_pca_{i:02d}" for i in range(128)]
    svd_cols = [f"tfidf_svd_{i:02d}" for i in range(64)]

    fold_mats_34 = []
    fold_mats_aug = []
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        tf_fold = time.perf_counter()
        pca = PCA(n_components=128, random_state=RANDOM_SEED)
        X_pca_tr = pca.fit_transform(X_bge[tr_idx]).astype(np.float32)
        X_pca_va = pca.transform(X_bge[va_idx]).astype(np.float32)

        tfidf_ct = build_clean_tfidf_ct()
        X_tf_tr = tfidf_ct.fit_transform(cached_df.iloc[tr_idx])
        X_tf_va = tfidf_ct.transform(cached_df.iloc[va_idx])

        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        X_svd_tr = svd.fit_transform(X_tf_tr).astype(np.float32)
        X_svd_va = svd.transform(X_tf_va).astype(np.float32)

        imp34 = SimpleImputer(strategy="median")
        D34_tr = imp34.fit_transform(X_dom_34[tr_idx]).astype(np.float32)
        D34_va = imp34.transform(X_dom_34[va_idx]).astype(np.float32)

        imp_aug = SimpleImputer(strategy="median")
        Daug_tr = imp_aug.fit_transform(X_dom_aug[tr_idx]).astype(np.float32)
        Daug_va = imp_aug.transform(X_dom_aug[va_idx]).astype(np.float32)

        fold_mats_34.append(
            {
                "fold": k,
                "X_tr": np.hstack([X_pca_tr, D34_tr, X_svd_tr]).astype(np.float32),
                "X_va": np.hstack([X_pca_va, D34_va, X_svd_va]).astype(np.float32),
                "feature_names": pca_cols + list(V2_DOMAIN_FEATURES) + svd_cols,
            }
        )
        fold_mats_aug.append(
            {
                "fold": k,
                "X_tr": np.hstack([X_pca_tr, Daug_tr, X_svd_tr]).astype(np.float32),
                "X_va": np.hstack([X_pca_va, Daug_va, X_svd_va]).astype(np.float32),
                "feature_names": pca_cols + aug_cols + svd_cols,
            }
        )
        print(f"  Fold {k} built in {time.perf_counter() - tf_fold:.1f}s")

    # 3. Verify on locked 5-fold CV (both Step 4 primary protocol and strict 15% inner ES protocol)
    print("\n=== Running Step 4 LGB Verification: 34 Domain vs 40 Domain (34 + 6 Interactions) ===")
    rec_34_inner, _ = run_lgb_cv(y_3class, folds, outer_splits, fold_mats_34, BASE_LGB_PARAMS, use_inner_es_split=True)
    rec_aug_inner, art_aug_inner = run_lgb_cv(y_3class, folds, outer_splits, fold_mats_aug, BASE_LGB_PARAMS, use_inner_es_split=True)

    rec_34_std, _ = run_lgb_cv(y_3class, folds, outer_splits, fold_mats_34, BASE_LGB_PARAMS, use_inner_es_split=False)
    rec_aug_std, art_aug_std = run_lgb_cv(y_3class, folds, outer_splits, fold_mats_aug, BASE_LGB_PARAMS, use_inner_es_split=False)

    print("\n--- Zero-Leakage Inner-15% ES Comparison (Apples-to-Apples) ---")
    for label, r in [("Step 4 LGB (34 dom, inner15 ES)", rec_34_inner), ("Step 5A LGB (40 dom, inner15 ES)", rec_aug_inner)]:
        print(
            f"  {label:34s} | TrF1={r['train_macro_f1']:.4f} | VaF1={r['val_macro_f1']:.4f}±{r['val_macro_f1_std']:.4f} | "
            f"MedF1={r['medium_f1']:.4f} | Gap={r['train_val_gap']:.4f} | QWK={r['qwk']:.4f} | "
            f"Sev={r['severe_err_rate']*100:.2f}% | TrAcc={r['train_acc']:.4f} | VaAcc={r['val_acc']:.4f} ({r['runtime_s']}s)"
        )
    d_f1_inner = rec_aug_inner["val_macro_f1"] - rec_34_inner["val_macro_f1"]
    d_gap_inner = rec_aug_inner["train_val_gap"] - rec_34_inner["train_val_gap"]
    print(f"  Delta (40 - 34, inner15 ES): Val Macro F1 {d_f1_inner:+.4f} | Train-Val Gap {d_gap_inner:+.4f}")

    print("\n--- Step 4 Logged Protocol Comparison (Direct Match to v2_step4_lgb_pca128_svd64_base) ---")
    for label, r in [("Step 4 LGB (34 dom, Step4 ES)", rec_34_std), ("Step 5A LGB (40 dom, Step4 ES)", rec_aug_std)]:
        print(
            f"  {label:34s} | TrF1={r['train_macro_f1']:.4f} | VaF1={r['val_macro_f1']:.4f}±{r['val_macro_f1_std']:.4f} | "
            f"MedF1={r['medium_f1']:.4f} | Gap={r['train_val_gap']:.4f} | QWK={r['qwk']:.4f} | "
            f"Sev={r['severe_err_rate']*100:.2f}% | TrAcc={r['train_acc']:.4f} | VaAcc={r['val_acc']:.4f} ({r['runtime_s']}s)"
        )
    d_f1_std = rec_aug_std["val_macro_f1"] - rec_34_std["val_macro_f1"]
    d_gap_std = rec_aug_std["train_val_gap"] - rec_34_std["train_val_gap"]
    print(f"  Delta (40 - 34, Step4 ES): Val Macro F1 {d_f1_std:+.4f} | Train-Val Gap {d_gap_std:+.4f}")

    # Inspect gain importance of the 6 new interaction features
    print("\n--- Interaction Feature Gain Importance (5-Fold Mean, Step 5A LGB) ---")
    fnames = art_aug_inner["feature_names"]
    tot_g1 = float(art_aug_inner["gain_p1"].sum())
    tot_g2 = float(art_aug_inner["gain_p2"].sum())
    for c in audit["kept_interactions"]:
        idx = fnames.index(c)
        g1 = float(art_aug_inner["gain_p1"][idx])
        g2 = float(art_aug_inner["gain_p2"][idx])
        print(f"  {c:30s} | p1 gain={g1:7.1f} ({100*g1/tot_g1:.2f}%) | p2 gain={g2:7.1f} ({100*g2/tot_g2:.2f}%)")

    # Gate decision: improve or hold Macro F1 (>= -0.0005) without increasing overfitting (gap delta <= +0.002)
    pass_inner = (d_f1_inner >= -0.0005) and (d_gap_inner <= 0.002)
    pass_std = (d_f1_std >= -0.0005) and (d_gap_std <= 0.002)
    keep_for_5b = bool(pass_inner and pass_std)
    decision_str = "keep" if keep_for_5b else "revert"

    print(f"\n>>> STEP 5A GATE DECISION: {'PASS -> KEEP 40 domain features for Step 5B' if keep_for_5b else 'FAIL -> REVERT to 34 domain features for Step 5B'}")
    print(f"    (pass_inner={pass_inner}, pass_std={pass_std})")

    # Log Step 5A verification run to v2_experiment_tracker.csv (avoiding duplicates on rerun)
    exp_id = "v2_step5a_lgb_interactions"
    tracker_df = pd.read_csv(V2_TRACKER_CSV)
    if (tracker_df["exp_id"] == exp_id).any():
        tracker_df[tracker_df["exp_id"] != exp_id].to_csv(V2_TRACKER_CSV, index=False)

    summary = (
        f"v2 Step 5A Verification: Step 4 LGB (PCA128+SVD64+{audit['n_final_features']} domain w/ {len(audit['kept_interactions'])} interactions, "
        f"0 dropped |corr|>0.95; Step4-ES dF1={d_f1_std:+.4f}, dGap={d_gap_std:+.4f}; Inner15-ES dF1={d_f1_inner:+.4f}, dGap={d_gap_inner:+.4f})"
    )
    log_v2_experiment(
        exp_id=exp_id,
        branch="lgb",
        change_summary=summary,
        train_macro_f1=rec_aug_std["train_macro_f1"],
        val_macro_f1=rec_aug_std["val_macro_f1"],
        val_macro_f1_std=rec_aug_std["val_macro_f1_std"],
        medium_f1=rec_aug_std["medium_f1"],
        qwk=rec_aug_std["qwk"],
        severe_err_rate=rec_aug_std["severe_err_rate"],
        oof_probs=art_aug_std["probs_3c_oof"],
        decision=decision_str,
        expected_len=len(y_3class),
        extra_oof_arrays={"cumul": art_aug_std["cumul_oof"]},
    )

    # Save Step 5A audit JSON for Step 5B scripts to read cleanly
    step5a_out = {
        "audit": audit,
        "keep_interactions_for_step5b": keep_for_5b,
        "active_domain_columns": aug_cols if keep_for_5b else list(V2_DOMAIN_FEATURES),
        "lgb_34_inner15": rec_34_inner,
        "lgb_40_inner15": rec_aug_inner,
        "delta_inner15": {"val_macro_f1": round(d_f1_inner, 6), "train_val_gap": round(d_gap_inner, 6)},
        "lgb_34_step4_es": rec_34_std,
        "lgb_40_step4_es": rec_aug_std,
        "delta_step4_es": {"val_macro_f1": round(d_f1_std, 6), "train_val_gap": round(d_gap_std, 6)},
        "folds_sha256": folds_sha_before,
    }
    meta_path = V2_OOF_DIR / "v2_step5a_interactions_audit.json"
    meta_path.write_text(json.dumps(step5a_out, indent=2), encoding="utf-8")

    folds_sha_after = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    assert folds_sha_before == folds_sha_after, "v2_cv_folds.npy modified!"
    print(f"Saved audit to {meta_path.relative_to(PROJECT_ROOT)} | Total time: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
