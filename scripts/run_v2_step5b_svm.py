"""Step 5B — Branch C: Calibrated 2-Threshold Ordinal LinearSVC (v2_step5_svm).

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

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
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
MIN_DF_WORD = 5
MIN_DF_CHAR = 10
MAX_FEAT_TITLE = 3000
MAX_FEAT_DESC = 20000
MAX_FEAT_CHAR = 20000

C_GRID = [0.05, 0.10, 0.20]
T1_GRID = np.round(np.arange(0.36, 0.661, 0.02), 2)
T2_GRID = np.round(np.arange(0.34, 0.641, 0.02), 2)


def make_ordinal_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int)
    return (y_arr >= 1).astype(int), (y_arr >= 2).astype(int)


def build_step3_tfidf_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf_title",
                TfidfVectorizer(
                    max_features=MAX_FEAT_TITLE,
                    ngram_range=(1, 2),
                    min_df=MIN_DF_WORD,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
                "title_clean_v2",
            ),
            (
                "tfidf_desc",
                TfidfVectorizer(
                    max_features=MAX_FEAT_DESC,
                    ngram_range=(1, 2),
                    min_df=MIN_DF_WORD,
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
                    min_df=MIN_DF_CHAR,
                    max_df=0.95,
                    max_features=MAX_FEAT_CHAR,
                    sublinear_tf=True,
                ),
                "description_clean_v2",
            ),
        ],
        remainder="drop",
    )


def main() -> None:
    t_total = time.perf_counter()
    folds_sha_before = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()

    # Read Step 5A decision on whether to keep the interaction features
    audit_path = V2_OOF_DIR / "v2_step5a_interactions_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"Run Step 5A first; missing {audit_path}")
    step5a_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    use_interactions = bool(step5a_audit["keep_interactions_for_step5b"])
    active_domain_cols = list(step5a_audit["active_domain_columns"])

    cached_df, feat_cols = load_v2_cached_features()
    assert len(cached_df) == EXPECTED_TRAIN_ROWS
    assert feat_cols == V2_DOMAIN_FEATURES

    if use_interactions:
        dom_df, _ = add_v2_step5_interactions(cached_df[V2_DOMAIN_FEATURES], corr_threshold=0.95)
        assert list(dom_df.columns) == active_domain_cols
    else:
        dom_df = cached_df[V2_DOMAIN_FEATURES].astype(np.float64).copy()
        assert list(dom_df.columns) == active_domain_cols

    y_3class = cached_df["y_3class"].to_numpy(dtype=int)
    folds = load_v2_folds(expected_len=len(cached_df))
    verify_v2_folds(folds, y_3class, n_splits=N_SPLITS)
    outer_splits = iter_v2_folds(folds)

    X_emb = np.load(BGE_EMBEDDINGS_PATH).astype(np.float32)
    assert X_emb.shape == (EXPECTED_TRAIN_ROWS, 768) and np.isfinite(X_emb).all()

    print("=== Step 5B — Branch C: Calibrated 2-Threshold Ordinal LinearSVC ===")
    print(f"Using Step 5A interactions : {use_interactions} ({len(active_domain_cols)} domain features)")
    print(f"C sweep                    : {C_GRID}")

    # 1. Fit TF-IDF, numeric scaler, and BGE normalizer ONCE per fold and reuse across C sweep
    fold_feature_cache = []
    t_feat = time.perf_counter()
    for k, (tr_idx, va_idx) in enumerate(outer_splits):
        t_f = time.perf_counter()
        df_tr, df_va = cached_df.iloc[tr_idx], cached_df.iloc[va_idx]

        tfidf_ct = build_step3_tfidf_transformer()
        X_tr_tfidf = tfidf_ct.fit_transform(df_tr)
        X_va_tfidf = tfidf_ct.transform(df_va)

        num_pipe = build_v2_numeric_linear_pipeline(active_domain_cols)
        X_tr_num = num_pipe.fit_transform(dom_df.iloc[tr_idx][active_domain_cols])
        X_va_num = num_pipe.transform(dom_df.iloc[va_idx][active_domain_cols])
        assert np.isfinite(X_tr_num).all() and np.isfinite(X_va_num).all()

        norm_d = Normalizer(norm="l2")
        X_tr_bge = norm_d.fit_transform(X_emb[tr_idx]) * float(DENSE_SCALE)
        X_va_bge = norm_d.transform(X_emb[va_idx]) * float(DENSE_SCALE)

        X_tr = sparse.hstack(
            [X_tr_tfidf, sparse.csr_matrix(X_tr_num), sparse.csr_matrix(X_tr_bge)],
            format="csr",
        )
        X_va = sparse.hstack(
            [X_va_tfidf, sparse.csr_matrix(X_va_num), sparse.csr_matrix(X_va_bge)],
            format="csr",
        )
        fold_feature_cache.append(
            {
                "fold": k,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "y_tr": y_3class[tr_idx],
                "y_va": y_3class[va_idx],
                "X_tr": X_tr,
                "X_va": X_va,
                "n_tfidf": X_tr_tfidf.shape[1],
                "n_domain": X_tr_num.shape[1],
                "n_bge": X_tr_bge.shape[1],
            }
        )
        print(
            f"  Fold {k} ({time.perf_counter() - t_f:.1f}s) | "
            f"TF-IDF={X_tr_tfidf.shape[1]:,} + Domain={X_tr_num.shape[1]} + BGE={X_tr_bge.shape[1]} = {X_tr.shape[1]:,}"
        )
    print(f"All 5 fold feature matrices built in {time.perf_counter() - t_feat:.1f}s.\n")

    # 2. Sweep C in {0.05, 0.10, 0.20} with in-fold CalibratedClassifierCV(cv=3, method="sigmoid")
    y1_all, y2_all = make_ordinal_targets(y_3class)
    sweep_records = []
    sweep_artifacts = {}

    for c_val in C_GRID:
        t_run = time.perf_counter()
        c_tag = f"c{int(round(c_val * 100)):03d}"
        exp_id = f"v2_step5_svm_{c_tag}"

        p1_oof_raw = np.empty(len(y_3class), dtype=np.float64)
        p2_oof_raw = np.empty(len(y_3class), dtype=np.float64)
        p1_oof = np.empty(len(y_3class), dtype=np.float64)
        p2_oof = np.empty(len(y_3class), dtype=np.float64)

        tr_true_list = []
        tr_probas_list = []

        for k, fm in enumerate(fold_feature_cache):
            X_tr, X_va = fm["X_tr"], fm["X_va"]
            y_tr = fm["y_tr"]
            va_idx = fm["va_idx"]
            y1_tr, y2_tr = make_ordinal_targets(y_tr)

            inner_cv1 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED + k)
            inner_cv2 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED + k)

            cal1 = CalibratedClassifierCV(
                estimator=LinearSVC(C=float(c_val), dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=inner_cv1,
                ensemble=True,
                n_jobs=3,
            )
            cal2 = CalibratedClassifierCV(
                estimator=LinearSVC(C=float(c_val), dual=False, tol=1e-4, max_iter=1000, random_state=RANDOM_SEED + k),
                method="sigmoid",
                cv=inner_cv2,
                ensemble=True,
                n_jobs=3,
            )

            cal1.fit(X_tr, y1_tr)
            cal2.fit(X_tr, y2_tr)

            p1_va_r = cal1.predict_proba(X_va)[:, 1]
            p2_va_r = cal2.predict_proba(X_va)[:, 1]
            p1_tr_r = cal1.predict_proba(X_tr)[:, 1]
            p2_tr_r = cal2.predict_proba(X_tr)[:, 1]

            p1_oof_raw[va_idx] = p1_va_r
            p2_oof_raw[va_idx] = p2_va_r

            # Enforce monotonicity (p2 <= p1)
            p1_va, p2_va = enforce_ordinal_monotonicity(p1_va_r, p2_va_r)
            p1_tr, p2_tr = enforce_ordinal_monotonicity(p1_tr_r, p2_tr_r)

            p1_oof[va_idx] = p1_va
            p2_oof[va_idx] = p2_va
            tr_true_list.append(y_tr)
            tr_probas_list.append((p1_tr, p2_tr))

        assert np.all(p2_oof <= p1_oof + 1e-12), "Monotonicity violation after enforcement!"
        mono_viol_raw_rate = float(np.mean(p2_oof_raw > p1_oof_raw))
        mono_viol_raw_cnt = int(np.sum(p2_oof_raw > p1_oof_raw))
        mono_viol_post_cnt = int(np.sum(p2_oof > p1_oof))

        probs_3c_oof = combine_ordinal_probas(p1_oof, p2_oof)

        ll_p1 = float(log_loss(y1_all, np.clip(p1_oof, 1e-7, 1.0 - 1e-7)))
        ll_p2 = float(log_loss(y2_all, np.clip(p2_oof, 1e-7, 1.0 - 1e-7)))
        br_p1 = float(brier_score_loss(y1_all, p1_oof))
        br_p2 = float(brier_score_loss(y2_all, p2_oof))

        # Default (0.50, 0.50)
        def_tr_preds, def_va_preds, def_tr_accs, def_va_accs = [], [], [], []
        for k, fm in enumerate(fold_feature_cache):
            p1_tr, p2_tr = tr_probas_list[k]
            va_idx = fm["va_idx"]
            tr_p = predict_ordinal_cutoffs(p1_tr, p2_tr, 0.50, 0.50)
            va_p = predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], 0.50, 0.50)
            def_tr_preds.append(tr_p)
            def_va_preds.append(va_p)
            def_tr_accs.append(float(np.mean(tr_p == fm["y_tr"])))
            def_va_accs.append(float(np.mean(va_p == fm["y_va"])))
        res_def = evaluate_cv_predictions(y_3class, folds, tr_true_list, def_tr_preds, def_va_preds)

        # Nested-CV tuned (t1, t2) strictly on folds != k
        nst_tr_preds, nst_va_preds, nst_tr_accs, nst_va_accs, cutoffs = [], [], [], [], []
        for k, fm in enumerate(fold_feature_cache):
            va_idx = fm["va_idx"]
            mask_other = np.ones(len(y_3class), dtype=bool)
            mask_other[va_idx] = False
            t1_k, t2_k, _ = tune_ordinal_cutoffs_grid(
                p1_oof[mask_other], p2_oof[mask_other], y_3class[mask_other], T1_GRID, T2_GRID
            )
            p1_tr, p2_tr = tr_probas_list[k]
            tr_p = predict_ordinal_cutoffs(p1_tr, p2_tr, t1_k, t2_k)
            va_p = predict_ordinal_cutoffs(p1_oof[va_idx], p2_oof[va_idx], t1_k, t2_k)
            nst_tr_preds.append(tr_p)
            nst_va_preds.append(va_p)
            nst_tr_accs.append(float(np.mean(tr_p == fm["y_tr"])))
            nst_va_accs.append(float(np.mean(va_p == fm["y_va"])))
            cutoffs.append([float(t1_k), float(t2_k)])
        res_nst = evaluate_cv_predictions(y_3class, folds, tr_true_list, nst_tr_preds, nst_va_preds)

        rec = {
            "exp_id": exp_id,
            "C": float(c_val),
            "runtime_s": round(time.perf_counter() - t_run, 1),
            "train_macro_f1": res_nst["train_macro_f1"],
            "val_macro_f1": res_nst["val_macro_f1"],
            "val_macro_f1_std": res_nst["val_macro_f1_std"],
            "medium_f1": res_nst["medium_f1"],
            "train_val_gap": res_nst["train_val_gap"],
            "qwk": res_nst["qwk"],
            "severe_err_rate": res_nst["severe_err_rate"],
            "train_acc": float(np.mean(nst_tr_accs)),
            "train_acc_std": float(np.std(nst_tr_accs, ddof=1)),
            "val_acc": float(np.mean(nst_va_accs)),
            "val_acc_std": float(np.std(nst_va_accs, ddof=1)),
            "oof_acc": float(res_nst["oof_metrics"]["accuracy"]),
            "acc_gap": float(np.mean(nst_tr_accs) - np.mean(nst_va_accs)),
            "cutoffs": cutoffs,
            "per_fold": res_nst["per_fold"],
            "def_train_macro_f1": res_def["train_macro_f1"],
            "def_val_macro_f1": res_def["val_macro_f1"],
            "def_val_macro_f1_std": res_def["val_macro_f1_std"],
            "def_medium_f1": res_def["medium_f1"],
            "def_train_val_gap": res_def["train_val_gap"],
            "def_qwk": res_def["qwk"],
            "def_severe_err_rate": res_def["severe_err_rate"],
            "def_train_acc": float(np.mean(def_tr_accs)),
            "def_val_acc": float(np.mean(def_va_accs)),
            "log_loss_p1": ll_p1,
            "log_loss_p2": ll_p2,
            "brier_p1": br_p1,
            "brier_p2": br_p2,
            "mono_viol_raw_rate": mono_viol_raw_rate,
            "mono_viol_raw_count": mono_viol_raw_cnt,
            "mono_viol_post_count": mono_viol_post_cnt,
        }
        sweep_records.append(rec)
        sweep_artifacts[exp_id] = {
            "cumul_oof": np.column_stack([p1_oof, p2_oof]).astype(np.float32),
            "probs_3c_oof": probs_3c_oof.astype(np.float32),
        }
        print(
            f"[{exp_id:20s}] ({rec['runtime_s']:4.1f}s) | "
            f"TrF1={rec['train_macro_f1']:.4f} VaF1={rec['val_macro_f1']:.4f}±{rec['val_macro_f1_std']:.4f} "
            f"Med={rec['medium_f1']:.4f} Gap={rec['train_val_gap']:.4f} QWK={rec['qwk']:.4f} "
            f"Sev={rec['severe_err_rate']*100:.2f}% TrAcc={rec['train_acc']:.4f} VaAcc={rec['val_acc']:.4f} | "
            f"Def0.50={rec['def_val_macro_f1']:.4f} LL=({ll_p1:.4f},{ll_p2:.4f}) "
            f"RawMonoViol={mono_viol_raw_rate*100:.2f}% -> Post={mono_viol_post_cnt}",
            flush=True,
        )

    # 3. Winner selection (top Val Macro F1; within ±0.001 prefer smaller Train-Val gap, tie-break Medium F1)
    best_val_f1 = max(r["val_macro_f1"] for r in sweep_records)
    candidates = [r for r in sweep_records if (best_val_f1 - r["val_macro_f1"]) <= 0.001]
    candidates.sort(key=lambda r: (r["train_val_gap"], -r["medium_f1"], -r["val_macro_f1"]))
    winner = candidates[0]
    winner_id = winner["exp_id"]
    print(f"\n>>> Selected Branch C (SVM) Winner: {winner_id} (C={winner['C']:.2f})")

    # 4. Log all sweep runs to v2_experiment_tracker.csv (avoiding duplicate v2_step5_svm_* rows)
    tracker_before = pd.read_csv(V2_TRACKER_CSV)
    svm_ids = {r["exp_id"] for r in sweep_records}
    if tracker_before["exp_id"].isin(svm_ids).any():
        tracker_before[~tracker_before["exp_id"].isin(svm_ids)].to_csv(V2_TRACKER_CSV, index=False)

    dom_label = f"{len(active_domain_cols)} v2 domain" + (" (+6 interactions)" if use_interactions else "")
    for r in sweep_records:
        eid = r["exp_id"]
        dec = "keep" if eid == winner_id else "revert"
        r["decision"] = dec
        summary = (
            f"v2 Step 5B Branch C Calibrated 2-Threshold Ordinal LinearSVC "
            f"(TF-IDF(min_df=5/10) + {dom_label} + 0.5*BGE, C={r['C']:.2f}, "
            f"CalibratedClassifierCV(cv=3, sigmoid), mono-enforced, nested-CV cutoffs; "
            f"Def0.50 F1={r['def_val_macro_f1']:.4f}, RawMonoViol={r['mono_viol_raw_rate']*100:.2f}%)"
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
            expected_len=len(y_3class),
            extra_oof_arrays={"cumul": art["cumul_oof"]},
        )

    # 5. Save best (23189, 2) OOF array and best config JSON
    win_cumul = sweep_artifacts[winner_id]["cumul_oof"]
    assert win_cumul.shape == (EXPECTED_TRAIN_ROWS, 2)
    assert win_cumul.dtype == np.float32
    assert np.isfinite(win_cumul).all()
    assert np.all(win_cumul[:, 1] <= win_cumul[:, 0] + 1e-7)

    best_oof_path = V2_OOF_DIR / "v2_step5_svm_best_oof.npy"
    np.save(best_oof_path, win_cumul)

    best_cfg = {
        "exp_id": winner_id,
        "branch": "svm",
        "model_type": "Calibrated 2-threshold ordinal LinearSVC (p1=P(y>=1), p2=P(y>=2))",
        "oof_path": "results/v2_oof/v2_step5_svm_best_oof.npy",
        "oof_shape": list(win_cumul.shape),
        "oof_columns": ["p1_P_y_ge_1", "p2_P_y_ge_2"],
        "oof_dtype": "float32",
        "oof_3class_path": f"results/v2_oof/{winner_id}_oof.npy",
        "used_step5a_interactions": use_interactions,
        "domain_feature_count": len(active_domain_cols),
        "domain_feature_columns": active_domain_cols,
        "hyperparameters": {
            "C": winner["C"],
            "dual": False,
            "calibration_method": "sigmoid",
            "calibration_cv": 3,
            "calibration_ensemble": True,
            "monotonicity_enforced": "isotonic_midpoint_p2_le_p1",
            "random_state": RANDOM_SEED,
        },
        "cv_protocol": {
            "folds_path": "artifacts/v2_cv_folds.npy",
            "folds_sha256": folds_sha_before,
            "n_splits": N_SPLITS,
            "n_train_rows": EXPECTED_TRAIN_ROWS,
            "held_out_test_touched": False,
        },
        "nested_cv_cutoffs_per_fold": winner["cutoffs"],
        "median_cutoffs": [
            float(np.median([c[0] for c in winner["cutoffs"]])),
            float(np.median([c[1] for c in winner["cutoffs"]])),
        ],
        "metrics_nested_cv": {
            "train_macro_f1": round(winner["train_macro_f1"], 6),
            "val_macro_f1": round(winner["val_macro_f1"], 6),
            "val_macro_f1_std": round(winner["val_macro_f1_std"], 6),
            "medium_f1": round(winner["medium_f1"], 6),
            "train_val_gap": round(winner["train_val_gap"], 6),
            "qwk": round(winner["qwk"], 6),
            "severe_err_rate": round(winner["severe_err_rate"], 6),
            "train_accuracy": round(winner["train_acc"], 6),
            "val_accuracy": round(winner["val_acc"], 6),
            "val_accuracy_std": round(winner["val_acc_std"], 6),
            "oof_accuracy": round(winner["oof_acc"], 6),
            "accuracy_gap": round(winner["acc_gap"], 6),
        },
        "metrics_default_050_050": {
            "train_macro_f1": round(winner["def_train_macro_f1"], 6),
            "val_macro_f1": round(winner["def_val_macro_f1"], 6),
            "val_macro_f1_std": round(winner["def_val_macro_f1_std"], 6),
            "medium_f1": round(winner["def_medium_f1"], 6),
            "train_val_gap": round(winner["def_train_val_gap"], 6),
            "qwk": round(winner["def_qwk"], 6),
            "severe_err_rate": round(winner["def_severe_err_rate"], 6),
            "train_accuracy": round(winner["def_train_acc"], 6),
            "val_accuracy": round(winner["def_val_acc"], 6),
        },
        "ordinal_probability_diagnostics": {
            "log_loss_p1": round(winner["log_loss_p1"], 6),
            "log_loss_p2": round(winner["log_loss_p2"], 6),
            "brier_p1": round(winner["brier_p1"], 6),
            "brier_p2": round(winner["brier_p2"], 6),
            "raw_monotonicity_violation_rate": round(winner["mono_viol_raw_rate"], 6),
            "raw_monotonicity_violation_count": winner["mono_viol_raw_count"],
            "post_monotonicity_violation_count": winner["mono_viol_post_count"],
        },
        "sweep_summary": [
            {
                "exp_id": r["exp_id"],
                "C": r["C"],
                "train_macro_f1": round(r["train_macro_f1"], 6),
                "val_macro_f1": round(r["val_macro_f1"], 6),
                "val_macro_f1_std": round(r["val_macro_f1_std"], 6),
                "medium_f1": round(r["medium_f1"], 6),
                "train_val_gap": round(r["train_val_gap"], 6),
                "qwk": round(r["qwk"], 6),
                "severe_err_rate": round(r["severe_err_rate"], 6),
                "train_acc": round(r["train_acc"], 6),
                "val_acc": round(r["val_acc"], 6),
                "decision": r["decision"],
            }
            for r in sweep_records
        ],
        "per_fold_nested_cv": winner["per_fold"],
    }
    cfg_path = V2_OOF_DIR / "v2_step5_svm_best_config.json"
    cfg_path.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    folds_sha_after = hashlib.sha256(V2_FOLDS_NPY.read_bytes()).hexdigest()
    assert folds_sha_before == folds_sha_after, "v2_cv_folds.npy modified!"
    print(f"Saved best OOF: {best_oof_path.relative_to(PROJECT_ROOT)} {win_cumul.shape}")
    print(f"Saved config  : {cfg_path.relative_to(PROJECT_ROOT)} | Total time: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
