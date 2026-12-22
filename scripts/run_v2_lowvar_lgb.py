"""Low-Variance Branch B: Extra-Trees Regularized 2-Threshold Ordinal LightGBM.

Strictly leak-free locked 5-fold CV targeting Train-Val Macro F1 gap in [0.05, 0.10].
Uses strict 15% inner early stopping carved from tr_idx (zero val-fold ES exposure).
NEVER touches, loads, or evaluates on taco_test.csv.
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
try:
    from lightgbm.basic import LGBMDeprecationWarning

    warnings.filterwarnings("ignore", category=LGBMDeprecationWarning)
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (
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

T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)

COMMON_LGB = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "extra_trees": True,
    "path_smooth": 20.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "min_split_gain": 0.05,
    "learning_rate": 0.03,
    "n_estimators": 2000,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

LGB_CONFIGS = [
    (
        "v2_lowvar_lgb_et_d3",
        {
            **COMMON_LGB,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 150,
            "colsample_bytree": 0.12,
            "reg_lambda": 50.0,
            "reg_alpha": 8.0,
        },
    ),
    (
        "v2_lowvar_lgb_et_d4",
        {
            **COMMON_LGB,
            "max_depth": 4,
            "num_leaves": 10,
            "min_child_samples": 150,
            "colsample_bytree": 0.12,
            "reg_lambda": 50.0,
            "reg_alpha": 8.0,
        },
    ),
    (
        "v2_lowvar_lgb_et_d4_mod",
        {
            **COMMON_LGB,
            "max_depth": 4,
            "num_leaves": 12,
            "min_child_samples": 120,
            "colsample_bytree": 0.15,
            "reg_lambda": 35.0,
            "reg_alpha": 5.0,
        },
    ),
]


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def build_clean_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=3000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=20000, ngram_range=(1, 2), min_df=5, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_df=0.95, max_features=20000, sublinear_tf=True
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    assert feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_bge = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    dom_40_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    dom_cols = list(dom_40_df.columns)
    X_dom = dom_40_df.to_numpy(dtype=np.float32)

    print("=== Low-Variance Branch B: Extra-Trees Regularized LightGBM (Target Gap <= 0.10) ===")
    pca_cols = [f"bge_pca_{i:02d}" for i in range(128)]
    svd_cols = [f"tfidf_svd_{i:02d}" for i in range(64)]
    feature_names = pca_cols + dom_cols + svd_cols

    fold_mats = []
    t_feat = time.perf_counter()
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        tf = time.perf_counter()
        pca = PCA(n_components=128, random_state=RANDOM_SEED)
        X_pca_tr = pca.fit_transform(X_bge[tr_idx]).astype(np.float32)
        X_pca_va = pca.transform(X_bge[va_idx]).astype(np.float32)

        tfidf_ct = build_clean_tfidf_ct()
        X_tf_tr = tfidf_ct.fit_transform(cached_df.iloc[tr_idx])
        X_tf_va = tfidf_ct.transform(cached_df.iloc[va_idx])

        svd = TruncatedSVD(n_components=64, random_state=RANDOM_SEED)
        X_svd_tr = svd.fit_transform(X_tf_tr).astype(np.float32)
        X_svd_va = svd.transform(X_tf_va).astype(np.float32)

        imp = SimpleImputer(strategy="median")
        D_tr = imp.fit_transform(X_dom[tr_idx]).astype(np.float32)
        D_va = imp.transform(X_dom[va_idx]).astype(np.float32)

        fold_mats.append(
            {
                "fold": k,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "X_tr": pd.DataFrame(np.hstack([X_pca_tr, D_tr, X_svd_tr]).astype(np.float32), columns=feature_names),
                "X_va": pd.DataFrame(np.hstack([X_pca_va, D_va, X_svd_va]).astype(np.float32), columns=feature_names),
            }
        )
        print(f"  Fold {k} matrix built in {time.perf_counter() - tf:.1f}s", flush=True)
    print(f"All 5 fold matrices built in {time.perf_counter() - t_feat:.1f}s.\n", flush=True)

    sweep_records = []
    sweep_artifacts = {}

    for exp_id, params in LGB_CONFIGS:
        t_run = time.perf_counter()
        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        fold_tr_p1_all, fold_tr_p2_all = [], []
        fold_tr_true_all = []
        best_it1, best_it2 = [], []

        for k, fm in enumerate(fold_mats):
            tr_idx, va_idx = fm["tr_idx"], fm["va_idx"]
            X_tr_df, X_va_df = fm["X_tr"], fm["X_va"]
            y_tr_all = y_3class[tr_idx]

            # Strict 15% inner ES split carved from tr_idx (zero val-fold ES exposure)
            idx_loc = np.arange(len(y_tr_all))
            fit_loc, es_loc = train_test_split(
                idx_loc, test_size=0.15, stratify=y_tr_all, random_state=RANDOM_SEED + k
            )
            X_fit_df, y_fit = X_tr_df.iloc[fit_loc], y_tr_all[fit_loc]
            X_es_df, y_es = X_tr_df.iloc[es_loc], y_tr_all[es_loc]
            y1_fit, y2_fit = make_ordinal_targets(y_fit)
            y1_es, y2_es = make_ordinal_targets(y_es)

            clf1 = lgb.LGBMClassifier(**params)
            clf1.fit(
                X_fit_df,
                y1_fit,
                eval_set=[(X_es_df, y1_es)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )
            clf2 = lgb.LGBMClassifier(**params)
            clf2.fit(
                X_fit_df,
                y2_fit,
                eval_set=[(X_es_df, y2_es)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )

            best_it1.append(int(clf1.best_iteration_ or params["n_estimators"]))
            best_it2.append(int(clf2.best_iteration_ or params["n_estimators"]))

            # Predict on full tr_idx (aligned with MLP/SVM/LR for exact end-to-end ensemble Train gap)
            p1_tr_full, p2_tr_full = enforce_ordinal_monotonicity(
                clf1.predict_proba(X_tr_df)[:, 1], clf2.predict_proba(X_tr_df)[:, 1]
            )
            p1_va, p2_va = enforce_ordinal_monotonicity(
                clf1.predict_proba(X_va_df)[:, 1], clf2.predict_proba(X_va_df)[:, 1]
            )

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va
            fold_tr_p1_all.append(p1_tr_full)
            fold_tr_p2_all.append(p2_tr_full)
            fold_tr_true_all.append(y_tr_all)

        # Nested-CV cutoffs strictly on folds != k
        nst_tr_preds, nst_va_preds, cutoffs = [], [], []
        for k, (tr_idx, va_idx) in enumerate(outer_splits):
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
                p1_oof[tr_idx], p2_oof[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID
            )
            cutoffs.append([float(t1_k), float(t2_k)])
            nst_tr_preds.append(predict_ordinal_cutoffs(fold_tr_p1_all[k], fold_tr_p2_all[k], t1_k, t2_k))
            nst_va_preds.append(predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k))

        res = evaluate_cv_predictions(y_3class, folds, fold_tr_true_all, nst_tr_preds, nst_va_preds)
        tr_accs = [float(np.mean(yt == yp)) for yt, yp in zip(fold_tr_true_all, nst_tr_preds)]
        ll_p1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
        ll_p2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
        br_p1 = float(brier_score_loss(y1_all, p1_oof))
        br_p2 = float(brier_score_loss(y2_all, p2_oof))

        rec = {
            "exp_id": exp_id,
            "params": params,
            "train_macro_f1": res["train_macro_f1"],
            "val_macro_f1": res["val_macro_f1"],
            "val_macro_f1_std": res["val_macro_f1_std"],
            "medium_f1": res["medium_f1"],
            "train_val_gap": res["train_val_gap"],
            "qwk": res["qwk"],
            "severe_err_rate": res["severe_err_rate"],
            "train_acc": float(np.mean(tr_accs)),
            "val_acc": res["val_accuracy"],
            "ll_p1": ll_p1,
            "ll_p2": ll_p2,
            "brier_p1": br_p1,
            "brier_p2": br_p2,
            "best_it1": best_it1,
            "best_it2": best_it2,
            "cutoffs": cutoffs,
            "runtime_s": round(time.perf_counter() - t_run, 1),
        }
        sweep_records.append(rec)
        sweep_artifacts[exp_id] = {
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32),
            "fold_tr_p1": fold_tr_p1_all,
            "fold_tr_p2": fold_tr_p2_all,
        }
        print(
            f"[{exp_id:24s}] ({rec['runtime_s']:4.1f}s) | TrF1={rec['train_macro_f1']:.4f} "
            f"VaF1={rec['val_macro_f1']:.4f}±{rec['val_macro_f1_std']:.4f} Med={rec['medium_f1']:.4f} "
            f"Gap={rec['train_val_gap']:.4f} QWK={rec['qwk']:.4f} Sev={rec['severe_err_rate']*100:.2f}% "
            f"VaAcc={rec['val_acc']:.4f} LL=({ll_p1:.4f},{ll_p2:.4f})",
            flush=True,
        )

    # Select highest Val Macro F1 among configs strictly inside Train-Val gap <= 0.10
    in_budget = [r for r in sweep_records if r["train_val_gap"] <= 0.10]
    if in_budget:
        winner = max(in_budget, key=lambda r: (r["val_macro_f1"], -r["train_val_gap"]))
    else:
        winner = min(sweep_records, key=lambda r: r["train_val_gap"])
    winner_id = winner["exp_id"]
    print(f"\n>>> Selected Low-Var LGB Winner: {winner_id} (Val F1={winner['val_macro_f1']:.4f}, Gap={winner['train_val_gap']:.4f})")

    # Log to v2_experiment_tracker.csv cleanly
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    ids = {r["exp_id"] for r in sweep_records}
    if tracker_before["exp_id"].isin(ids).any():
        tracker_before[~tracker_before["exp_id"].isin(ids)].to_csv(V2_TRACKER_CSV, index=False)

    for r in sweep_records:
        eid = r["exp_id"]
        dec = "keep" if eid == winner_id else "revert"
        p = r["params"]
        summary = (
            f"v2 Low-Variance LGB (extra_trees=True, path_smooth=20, depth={p['max_depth']}, leaves={p['num_leaves']}, "
            f"mcs={p['min_child_samples']}, L2={p['reg_lambda']}/L1={p['reg_alpha']}, PCA128+SVD64+40 domain, "
            f"15% inner ES, mono-enforced, nested-CV cutoffs; LL=({r['ll_p1']:.4f},{r['ll_p2']:.4f}))"
        )
        art = sweep_artifacts[eid]
        log_v2_experiment(
            exp_id=eid,
            branch="lgb",
            change_summary=summary,
            train_macro_f1=r["train_macro_f1"],
            val_macro_f1=r["val_macro_f1"],
            val_macro_f1_std=r["val_macro_f1_std"],
            medium_f1=r["medium_f1"],
            qwk=r["qwk"],
            severe_err_rate=r["severe_err_rate"],
            oof_probs=art["probs_3c_oof"],
            decision=dec,
            expected_len=EXPECTED_TRAIN_ROWS,
            extra_oof_arrays={"cumul": art["cumul_oof"]},
        )

    # Save winner fold train/val probs for exact end-to-end ensemble Train-Val gap
    win_art = sweep_artifacts[winner_id]
    save_dict = {"cumul_oof": win_art["cumul_oof"]}
    for k in range(N_SPLITS):
        save_dict[f"tr_p1_f{k}"] = win_art["fold_tr_p1"][k].astype(np.float32)
        save_dict[f"tr_p2_f{k}"] = win_art["fold_tr_p2"][k].astype(np.float32)
    np.savez(V2_OOF_DIR / "v2_lowvar_lgb_fold_probs.npz", **save_dict)

    meta = {
        "winner_exp_id": winner_id,
        "train_macro_f1": winner["train_macro_f1"],
        "val_macro_f1": winner["val_macro_f1"],
        "val_macro_f1_std": winner["val_macro_f1_std"],
        "medium_f1": winner["medium_f1"],
        "train_val_gap": winner["train_val_gap"],
        "qwk": winner["qwk"],
        "severe_err_rate": winner["severe_err_rate"],
        "train_acc": winner["train_acc"],
        "val_acc": winner["val_acc"],
        "ll_p1": winner["ll_p1"],
        "ll_p2": winner["ll_p2"],
    }
    (V2_OOF_DIR / "v2_lowvar_lgb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"Saved v2_lowvar_lgb_fold_probs.npz | Total time: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
