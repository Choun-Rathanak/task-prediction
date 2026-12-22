"""Low-Variance Branch C: Pruned-TF-IDF Calibrated Ordinal LinearSVC (+ Step 3 LR train-prob export).

Strictly leak-free locked 5-fold CV targeting Train-Val Macro F1 gap in [0.05, 0.10].
Prunes TF-IDF to recurring tokens (min_df=15 words / 30 char_wb, max ~20k features)
to prevent memorizing rare problem-story n-grams.
NEVER touches, loads, or evaluates on taco_test.csv.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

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
    build_v2_numeric_linear_pipeline,
    load_v2_cached_features,
)

DENSE_SCALE = 0.5
C_GRID = [0.03, 0.05, 0.08]
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)
_LR_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def make_l2_lr(c_val: float) -> LogisticRegression:
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(
            alpha=1.0 / float(c_val), l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED
        )
    return LogisticRegression(C=float(c_val), penalty="l2", solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED)


def build_pruned_tfidf_ct() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=2000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=10000, ngram_range=(1, 2), min_df=15, max_df=0.95, sublinear_tf=True, stop_words=None
                ),
                "description_clean_v2",
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_df=0.95, max_features=8000, sublinear_tf=True
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


def build_step3_tfidf_ct() -> ColumnTransformer:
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
    assert len(cached_df) == EXPECTED_TRAIN_ROWS and feat_cols == V2_DOMAIN_FEATURES
    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    y1_all, y2_all = make_ordinal_targets(y_3class)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_emb = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    dom_40_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
    cols_40 = list(dom_40_df.columns)

    # -------------------------------------------------------------------------
    # Part 1: Export exact in-fold train probs for locked Step 3 LR (C=0.30)
    # -------------------------------------------------------------------------
    print("=== Part 1: Exporting Locked Step 3 LR (v2_step3_lr_bge_c030) Per-Fold Train Probs ===", flush=True)
    t_lr = time.perf_counter()
    lr_p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    lr_p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
    lr_save = {}
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        df_tr, df_va = cached_df.iloc[tr_idx], cached_df.iloc[va_idx]
        tf = build_step3_tfidf_ct()
        X_tf_tr, X_tf_va = tf.fit_transform(df_tr), tf.transform(df_va)
        np34 = build_v2_numeric_linear_pipeline(V2_DOMAIN_FEATURES)
        X_n_tr, X_n_va = np34.fit_transform(df_tr[V2_DOMAIN_FEATURES]), np34.transform(df_va[V2_DOMAIN_FEATURES])
        nb = Normalizer(norm="l2")
        X_b_tr, X_b_va = nb.fit_transform(X_emb[tr_idx]) * DENSE_SCALE, nb.transform(X_emb[va_idx]) * DENSE_SCALE
        X_tr = sparse.hstack([X_tf_tr, sparse.csr_matrix(X_n_tr), sparse.csr_matrix(X_b_tr)], format="csr")
        X_va = sparse.hstack([X_tf_va, sparse.csr_matrix(X_n_va), sparse.csr_matrix(X_b_va)], format="csr")

        y1_tr, y2_tr = make_ordinal_targets(y_3class[tr_idx])
        c1 = make_l2_lr(0.30).fit(X_tr, y1_tr)
        c2 = make_l2_lr(0.30).fit(X_tr, y2_tr)
        lr_p1_oof[va_idx] = c1.predict_proba(X_va)[:, 1]
        lr_p2_oof[va_idx] = c2.predict_proba(X_va)[:, 1]
        lr_save[f"tr_p1_f{k}"] = c1.predict_proba(X_tr)[:, 1].astype(np.float32)
        lr_save[f"tr_p2_f{k}"] = c2.predict_proba(X_tr)[:, 1].astype(np.float32)

    lr_cumul_ref = np.load(V2_OOF_DIR / "v2_step3_lr_best_oof.npy")
    lr_cumul_new = np.column_stack([lr_p1_oof, lr_p2_oof]).astype(np.float32)
    max_diff = float(np.max(np.abs(lr_cumul_ref - lr_cumul_new)))
    assert max_diff < 1e-4, f"Step 3 LR reproduction mismatch: {max_diff}"
    lr_save["cumul_oof"] = lr_cumul_ref
    np.savez(V2_OOF_DIR / "v2_lowvar_lr_fold_probs.npz", **lr_save)
    print(f"  Verified exact Step 3 LR parity (max|diff|={max_diff:.2e}) in {time.perf_counter()-t_lr:.1f}s.\n", flush=True)

    # -------------------------------------------------------------------------
    # Part 2: Low-Variance Pruned-TF-IDF Calibrated LinearSVC Sweep
    # -------------------------------------------------------------------------
    print("=== Part 2: Low-Variance Pruned-TF-IDF LinearSVC (min_df=15/30, max ~20k) ===", flush=True)
    fold_cache = []
    t_feat = time.perf_counter()
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        df_tr, df_va = cached_df.iloc[tr_idx], cached_df.iloc[va_idx]
        tf = build_pruned_tfidf_ct()
        X_tf_tr, X_tf_va = tf.fit_transform(df_tr), tf.transform(df_va)
        np40 = build_v2_numeric_linear_pipeline(cols_40)
        X_n_tr, X_n_va = np40.fit_transform(dom_40_df.iloc[tr_idx]), np40.transform(dom_40_df.iloc[va_idx])
        nb = Normalizer(norm="l2")
        X_b_tr, X_b_va = nb.fit_transform(X_emb[tr_idx]) * DENSE_SCALE, nb.transform(X_emb[va_idx]) * DENSE_SCALE
        X_tr = sparse.hstack([X_tf_tr, sparse.csr_matrix(X_n_tr), sparse.csr_matrix(X_b_tr)], format="csr")
        X_va = sparse.hstack([X_tf_va, sparse.csr_matrix(X_n_va), sparse.csr_matrix(X_b_va)], format="csr")
        fold_cache.append(
            {
                "fold": k,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "y_tr": y_3class[tr_idx],
                "X_tr": X_tr,
                "X_va": X_va,
                "n_tfidf": X_tf_tr.shape[1],
            }
        )
        print(f"  Fold {k}: Pruned TF-IDF={X_tf_tr.shape[1]:,} -> Total={X_tr.shape[1]:,}", flush=True)
    print(f"All 5 pruned fold matrices built in {time.perf_counter() - t_feat:.1f}s.\n", flush=True)

    sweep_records = []
    sweep_artifacts = {}

    for c_val in C_GRID:
        t_run = time.perf_counter()
        c_tag = f"c{int(round(c_val * 100)):03d}"
        exp_id = f"v2_lowvar_svm_pruned_{c_tag}"

        p1_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        p2_oof = np.empty(EXPECTED_TRAIN_ROWS, dtype=np.float64)
        fold_tr_p1, fold_tr_p2, fold_tr_true = [], [], []

        for k, fm in enumerate(fold_cache):
            X_tr, X_va = fm["X_tr"], fm["X_va"]
            y_tr = fm["y_tr"]
            va_idx = fm["va_idx"]
            y1_tr, y2_tr = make_ordinal_targets(y_tr)

            cal1 = CalibratedClassifierCV(
                estimator=LinearSVC(C=float(c_val), dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED + k),
                ensemble=True,
                n_jobs=3,
            ).fit(X_tr, y1_tr)
            cal2 = CalibratedClassifierCV(
                estimator=LinearSVC(C=float(c_val), dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED + k),
                ensemble=True,
                n_jobs=3,
            ).fit(X_tr, y2_tr)

            p1_va, p2_va = enforce_ordinal_monotonicity(
                cal1.predict_proba(X_va)[:, 1], cal2.predict_proba(X_va)[:, 1]
            )
            p1_tr, p2_tr = enforce_ordinal_monotonicity(
                cal1.predict_proba(X_tr)[:, 1], cal2.predict_proba(X_tr)[:, 1]
            )

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va
            fold_tr_p1.append(p1_tr)
            fold_tr_p2.append(p2_tr)
            fold_tr_true.append(y_tr)

        nst_tr_preds, nst_va_preds, cutoffs = [], [], []
        for k, fm in enumerate(fold_cache):
            tr_idx, va_idx = fm["tr_idx"], fm["va_idx"]
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
                p1_oof[tr_idx], p2_oof[tr_idx], y_3class[tr_idx], T1_GRID, T2_GRID
            )
            cutoffs.append([float(t1_k), float(t2_k)])
            nst_tr_preds.append(predict_ordinal_cutoffs(fold_tr_p1[k], fold_tr_p2[k], t1_k, t2_k))
            nst_va_preds.append(predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k))

        res = evaluate_cv_predictions(y_3class, folds, fold_tr_true, nst_tr_preds, nst_va_preds)
        tr_accs = [float(np.mean(yt == yp)) for yt, yp in zip(fold_tr_true, nst_tr_preds)]
        ll_p1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
        ll_p2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))

        rec = {
            "exp_id": exp_id,
            "C": float(c_val),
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
            "cutoffs": cutoffs,
            "runtime_s": round(time.perf_counter() - t_run, 1),
        }
        sweep_records.append(rec)
        sweep_artifacts[exp_id] = {
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": combine_ordinal_probas(p1_oof, p2_oof).astype(np.float32),
            "fold_tr_p1": fold_tr_p1,
            "fold_tr_p2": fold_tr_p2,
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
    print(f"\n>>> Selected Low-Var SVM Winner: {winner_id} (Val F1={winner['val_macro_f1']:.4f}, Gap={winner['train_val_gap']:.4f})")

    # Log to tracker
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    ids = {r["exp_id"] for r in sweep_records}
    if tracker_before["exp_id"].isin(ids).any():
        tracker_before[~tracker_before["exp_id"].isin(ids)].to_csv(V2_TRACKER_CSV, index=False)

    for r in sweep_records:
        eid = r["exp_id"]
        dec = "keep" if eid == winner_id else "revert"
        summary = (
            f"v2 Low-Variance Pruned-TF-IDF Calibrated LinearSVC (min_df=15/30, max ~20k TF-IDF + 40 domain + 0.5*BGE, "
            f"C={r['C']:.2f}, dual=False, CalibratedClassifierCV(cv=3, sigmoid), mono-enforced, nested-CV cutoffs; "
            f"LL=({r['ll_p1']:.4f},{r['ll_p2']:.4f}))"
        )
        art = sweep_artifacts[eid]
        log_v2_experiment(
            exp_id=eid,
            branch="svm",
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

    win_art = sweep_artifacts[winner_id]
    save_dict = {"cumul_oof": win_art["cumul_oof"]}
    for k in range(N_SPLITS):
        save_dict[f"tr_p1_f{k}"] = win_art["fold_tr_p1"][k].astype(np.float32)
        save_dict[f"tr_p2_f{k}"] = win_art["fold_tr_p2"][k].astype(np.float32)
    np.savez(V2_OOF_DIR / "v2_lowvar_svm_fold_probs.npz", **save_dict)

    meta = {
        "winner_exp_id": winner_id,
        "C": winner["C"],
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
    (V2_OOF_DIR / "v2_lowvar_svm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    assert hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest() == folds_sha_before
    print(f"Saved v2_lowvar_svm_fold_probs.npz & v2_lowvar_lr_fold_probs.npz | Total time: {time.perf_counter()-t_total:.1f}s")


if __name__ == "__main__":
    main()
