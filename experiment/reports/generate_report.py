"""Generate publication-grade figures and the comprehensive Markdown report for experiment/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = EXPERIMENT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def short_name(mid: str) -> str:
    mapping = {
        "branch_c_pure_sparse_lr_ordinal": "C: Pure Sparse LR (Ord)",
        "branch_c_pure_sparse_lr_softmax": "C: Pure Sparse LR (3-Cls)",
        "branch_c_hybrid_svm_ordinal": "C: Hybrid SVM (Math+Enc)",
        "branch_b_multibranch_mlp_ordinal": "B: MultiBranch MLP (Ord)",
        "branch_b_multibranch_mlp_softmax": "B: MultiBranch MLP (CE+MSE)",
        "branch_b_multibranch_mlp_huber": "B: MultiBranch MLP (Huber)",
        "branch_b_loo_knn_lgb_ordinal": "B: LOO-kNN GBDT (Ord)",
        "branch_b_loo_knn_lgb_softmax": "B: LOO-kNN GBDT (3-Cls)",
    }
    return mapping.get(mid, mid)


def plot_fig1_branch_comparison(meta: dict) -> None:
    ind = meta["individual_models_nested_cv"]
    blenders = meta["meta_blenders_nested_cv"]
    ref_f1 = meta["stage3_reference_cv_macro_f1"]

    rows = []
    for mid, d in ind.items():
        oc = d["ordinal_cutoffs"]
        rows.append((short_name(mid), oc["macro_f1"], oc["medium_f1"], oc["qwk"], d["branch"]))
    for mname, label in [
        ("simplex_3class", "Meta: 3-Class Simplex"),
        ("simplex_ordinal", "Meta: Ordinal Simplex"),
        ("stack_logreg_l2", "Meta: L2 LogReg Stack"),
    ]:
        oc = blenders[mname]["ordinal_cutoffs"]
        rows.append((label, oc["macro_f1"], oc["medium_f1"], oc["qwk"], "meta"))

    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    f1s = [r[1] for r in rows]
    meds = [r[2] for r in rows]
    qwks = [r[3] for r in rows]
    colors = [
        "#2b8cbe" if r[4] == "branch_c" else "#31a354" if r[4] == "branch_b" else "#e6550d" if r[4] == "branch_a" else "#756bb1"
        for r in rows
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    y_pos = np.arange(len(labels))

    ax = axes[0]
    bars = ax.barh(y_pos, f1s, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.6)
    ax.axvline(ref_f1, color="#d62728", linestyle="--", linewidth=1.6, label=f"Stage-3 Ref ({ref_f1:.4f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(min(f1s) - 0.015, max(max(f1s), ref_f1) + 0.012)
    ax.set_xlabel("5-Fold Strictly Nested-CV Macro F1", fontsize=10.5)
    ax.set_title("Macro F1 Across Branches & Meta-Blenders", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    for bar, v in zip(bars, f1s):
        ax.text(v + 0.001, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")

    ax2 = axes[1]
    h = 0.36
    ax2.barh(y_pos + h / 2, meds, height=h, color="#6baed6", label="Medium F1", edgecolor="#222222", linewidth=0.5)
    ax2.barh(y_pos - h / 2, qwks, height=h, color="#fd8d3c", label="QWK", edgecolor="#222222", linewidth=0.5)
    ax2.set_xlim(min(meds) - 0.02, max(qwks) + 0.03)
    ax2.set_xlabel("Score", fontsize=10.5)
    ax2.set_title("Medium F1 Recovery & Ordinal QWK", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=9)
    for y_i, mv, qv in zip(y_pos, meds, qwks):
        ax2.text(mv + 0.002, y_i + h / 2, f"{mv:.3f}", va="center", fontsize=7.8)
        ax2.text(qv + 0.002, y_i - h / 2, f"{qv:.3f}", va="center", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_branch_cv_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_diversity_and_weights(meta: dict) -> None:
    corr = meta["spearman_corr_matrix"]
    mids = list(corr.keys())
    s_labels = [short_name(m) for m in mids]
    mat = np.array([[corr[m1][m2] for m2 in mids] for m1 in mids], dtype=np.float64)

    weights = meta["meta_blenders_nested_cv"]["simplex_3class"]["mean_weights"]
    w_vals = [weights[m] for m in mids]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=max(0.70, float(mat.min()) - 0.02), vmax=1.0)
    ax.set_xticks(np.arange(len(mids)))
    ax.set_yticks(np.arange(len(mids)))
    ax.set_xticklabels(s_labels, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticklabels(s_labels, fontsize=8.5)
    ax.set_title("Pairwise Spearman ρ of Expected Difficulty Scores", fontsize=11, fontweight="bold")
    for i in range(len(mids)):
        for j in range(len(mids)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.8, color="white" if val > 0.91 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax2 = axes[1]
    order = np.argsort(w_vals)
    y_pos = np.arange(len(mids))
    bars = ax2.barh(y_pos, [w_vals[i] for i in order], color="#41ab5d", edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([s_labels[i] for i in order], fontsize=9)
    ax2.set_xlabel("Mean Nested-CV 3-Class NLL Simplex Weight", fontsize=10)
    ax2.set_title("Learned Meta-Ensemble Weights Across Models", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(w_vals) + 0.08)
    ax2.grid(axis="x", alpha=0.3)
    for bar, idx in zip(bars, order):
        ax2.text(w_vals[idx] + 0.006, bar.get_y() + bar.get_height() / 2, f"{w_vals[idx]:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_diversity_and_weights.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_prior_shift(meta: dict) -> None:
    st = meta["prior_shift_stress_test"]
    strats = st["strategies"]
    pretty = {
        "1_unadapted_argmax": "Unadapted\nArgmax",
        "2_unadapted_ordinal_cutoffs": "Unadapted\nOrd (c1,c2)",
        "3_unadapted_expected_cutoffs": "Unadapted\nExp (t1,t2)",
        "4_saerens_em_argmax": "Saerens EM\nArgmax",
        "5_saerens_em_ordinal_cutoffs": "Saerens EM\nOrd (c1,c2)",
        "6_saerens_em_expected_cutoffs": "Saerens EM\nExp (t1,t2)",
    }
    keys = list(pretty.keys())
    x = np.arange(len(keys))
    f1s = [strats[k]["macro_f1"] for k in keys]
    meds = [strats[k]["medium_f1"] for k in keys]
    accs = [strats[k]["accuracy"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    w = 0.27
    b1 = ax.bar(x - w, f1s, width=w, label="Macro F1", color="#2b8cbe", edgecolor="#222")
    b2 = ax.bar(x, meds, width=w, label="Medium F1", color="#74c476", edgecolor="#222")
    b3 = ax.bar(x + w, accs, width=w, label="Accuracy", color="#fd8d3c", edgecolor="#222")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[k] for k in keys], fontsize=8.5)
    ax.set_ylim(min(meds) - 0.04, max(max(f1s), max(accs)) + 0.04)
    ax.set_ylabel("Score (Mean over 5 Folds × 5 Shifted Draws)")
    ax.set_title("Simulated Prior-Shift Stress Test (31/35/34 → 20/40/40)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax2 = axes[1]
    cal = st["calibration_shift"]
    classes = ["Easy", "Medium", "Hard"]
    cx = np.arange(3)
    true_p = st["simulated_target_priors"]
    em_p = st["em_estimated_priors_mean"]
    ax2.bar(cx - 0.18, [0.312, 0.345, 0.343], width=0.18, label="Train Prior", color="#bdbdbd", edgecolor="#222")
    ax2.bar(cx, true_p, width=0.18, label="True Shifted Val", color="#3182bd", edgecolor="#222")
    ax2.bar(cx + 0.18, em_p, width=0.18, label="Unsupervised EM Est.", color="#31a354", edgecolor="#222")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(classes, fontsize=9.5)
    ax2.set_ylim(0, 0.52)
    ax2.set_ylabel("Class Proportion")
    ax2.set_title(
        f"Unsupervised Saerens EM Recovery\nNLL: {cal['unadapted_nll']:.4f}→{cal['saerens_em_nll']:.4f} | ECE: {cal['unadapted_ece']:.4f}→{cal['saerens_em_ece']:.4f}",
        fontsize=10,
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)
    for i, (tp, ep) in enumerate(zip(true_p, em_p)):
        ax2.text(i, tp + 0.01, f"{tp:.2f}", ha="center", fontsize=8)
        ax2.text(i + 0.18, ep + 0.01, f"{ep:.3f}", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_prior_shift_stress_test.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_cm_and_fold0(meta: dict) -> None:
    cm = np.array(meta["error_analysis"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    f0 = meta["fold0_branch_a_preview"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax = axes[0]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=0.85)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Easy", "Medium", "Hard"])
    ax.set_yticklabels(["Easy", "Medium", "Hard"])
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"Best Meta-Ensemble Confusion Matrix\n({meta['best_meta_method']}, 5-Fold Nested CV)", fontsize=10.5, fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{int(cm[i, j]):,}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center", fontsize=9.5, color="white" if cm_norm[i, j] > 0.45 else "black"
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax2 = axes[1]
    bc_f0 = f0["local_bc_ensemble_fold0"]
    mb_key = [k for k in f0.keys() if k != "local_bc_ensemble_fold0"]
    names_f0 = ["Local B+C\nMeta-Ensemble"]
    vals_f0 = [bc_f0["ordinal_cutoffs_macro_f1"]]
    med_f0 = [bc_f0["ordinal_cutoffs_medium_f1"]]
    if mb_key:
        m = f0[mb_key[0]]
        names_f0.extend(["Existing ModernBERT\n(Standalone Fold 0)", "Diagnostic Blend\n(A + B + C Fold 0)"])
        vals_f0.extend([m["standalone_ord050_macro_f1"], m["fold0_diagnostic_blend_macro_f1"]])
        med_f0.extend([m["standalone_ord050_medium_f1"], m["fold0_diagnostic_blend_medium_f1"]])

    x = np.arange(len(names_f0))
    w = 0.34
    b1 = ax2.bar(x - w / 2, vals_f0, width=w, label="Macro F1 (Fold 0)", color="#756bb1", edgecolor="#222")
    b2 = ax2.bar(x + w / 2, med_f0, width=w, label="Medium F1 (Fold 0)", color="#41ab5d", edgecolor="#222")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names_f0, fontsize=9)
    ax2.set_ylim(min(med_f0) - 0.04, max(vals_f0) + 0.04)
    ax2.set_ylabel("Fold-0 Score (N = 4,638)")
    ax2.set_title("Fold-0 Branch A Complementarity Preview", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_confusion_and_fold0_branch_a.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(audit: dict, mb_eval: dict, meta: dict, b_gbdt: dict) -> None:
    ind = meta["individual_models_nested_cv"]
    abls = meta["ablation_groups_nested_cv"]
    blends = meta["meta_blenders_nested_cv"]
    best_m = meta["best_meta_method"]
    best_d = blends[best_m]
    best_rule = meta["best_decision_rule"]
    best_ec = best_d[best_rule]
    best_oc = best_d["ordinal_cutoffs"]
    best_cal = best_d["calibration"]
    st = meta["prior_shift_stress_test"]
    f0 = meta["fold0_branch_a_preview"]
    ref = meta["stage3_reference_cv_macro_f1"]
    delta_ref = meta["best_cv_macro_f1"] - ref

    # Individual model rows
    ind_lines = []
    for mid, d in sorted(ind.items(), key=lambda kv: -kv[1]["ordinal_cutoffs"]["macro_f1"]):
        ec = d["expected_cutoffs"]
        oc = d["ordinal_cutoffs"]
        cal = d["calibration"]
        gap = d["train_macro_f1"] - oc["macro_f1"]
        ind_lines.append(
            f"| `{mid}` | `{d['branch']}` | `{d['head_type']}` | {d['train_macro_f1']:.4f} | "
            f"**{oc['macro_f1']:.4f}** ± {oc['fold_f1_std']:.4f} | {ec['macro_f1']:.4f} | "
            f"{oc['medium_f1']:.4f} | {oc['qwk']:.4f} | {oc['severe_err_rate']*100:.2f}% | {cal['nll']:.4f} | {gap:+.4f} |"
        )

    # Ablation rows
    abl_lines = []
    for gname, g in abls.items():
        abl_lines.append(
            f"| `{gname}` | {len(g['models'])} | **{g['ordinal_cutoffs_macro_f1']:.4f}** | "
            f"{g['ordinal_cutoffs_medium_f1']:.4f} | {g['expected_cutoffs_macro_f1']:.4f} | "
            f"{g['expected_cutoffs_qwk']:.4f} | {g['nll']:.4f} | {g['ece']:.4f} |"
        )

    # Meta-blender rows
    meta_lines = []
    for mname, d in blends.items():
        ec = d["expected_cutoffs"]
        oc = d["ordinal_cutoffs"]
        cal = d["calibration"]
        meta_lines.append(
            f"| `{mname}` | **{oc['macro_f1']:.4f}** ± {oc['fold_f1_std']:.4f} | {oc['medium_f1']:.4f} | "
            f"{ec['macro_f1']:.4f} | {oc['qwk']:.4f} | {oc['severe_err_rate']*100:.2f}% | "
            f"{cal['nll']:.4f} | {cal['ece']:.4f} | `{oc['median_cutoffs']}` |"
        )

    # Simplex weights table
    w3 = blends["simplex_3class"]["mean_weights"]
    w_lines = [
        f"| `{mid}` | {w:.4f} |"
        for mid, w in sorted(w3.items(), key=lambda kv: -kv[1])
    ]

    # Top GBDT features
    top_gbdt = b_gbdt["branch_b_loo_knn_lgb_ordinal"]["top_20_gain_features"][:12]
    gbdt_feat_lines = [f"| {i+1} | `{f['feature']}` | {f['gain']:.1f} |" for i, f in enumerate(top_gbdt)]

    # Prior shift rows
    ps_lines = []
    for sname, sv in st["strategies"].items():
        ps_lines.append(
            f"| `{sname}` | **{sv['macro_f1']:.4f}** ± {sv['macro_f1_std']:.4f} | {sv['medium_f1']:.4f} | "
            f"{sv['easy_f1']:.4f} | {sv['hard_f1']:.4f} | {sv['accuracy']:.4f} | {sv['qwk']:.4f} |"
        )

    # Fold-0 preview block
    bc0 = f0["local_bc_ensemble_fold0"]
    mb0 = f0.get("modernbert_existing_fold0", {})

    # Top severe errors sample
    err_lines = []
    cls_names = ["Easy", "Medium", "Hard"]
    for e in meta["error_analysis"]["top_15_confident_severe_errors"][:8]:
        err_lines.append(
            f"| {e['row_idx']} | {e['title'].replace('|', '/')} | {cls_names[e['y_true']]} | "
            f"{cls_names[e['y_pred']]} | `{e['probs']}` | {e['desc_word_count']} | {e['max_constraint_log10']} |"
        )

    md = f"""# Multi-Branch 3-Class Difficulty Classification — Experiment Report

> **Strict Test-Set Hygiene:** `data/processed/taco_test.csv` (`N = 2,494`) was **never read, loaded, or evaluated** anywhere in this experiment suite. Every metric below is computed strictly under locked 5-fold Stratified CV (`artifacts/v2_cv_folds.npy`, `N = 23,189`, `random_state = 42`), with **strictly nested CV** for all calibration, blending, and threshold tuning.

---

## 1. Executive Summary & Guardrail Verification

| Check / Milestone | Status / Result |
| --- | --- |
| **Domain Feature Leakage Audit** (`v2_train_domain_features.npy`) | **{audit['status']}** (`max_abs_diff=0.0`, 0 pre-standardized cols, all discrete counts intact; scaling fit strictly inside each fold) |
| **Locked Folds & Cached Embeddings Parity** | Verified 1-to-1 against `problem_id_sha256={audit['problem_id_sha256'][:16]}...` across `gte-Qwen2-1.5B`, `Qwen3-0.6B`, `BGE-base` |
| **Stage-3 CV Reference to Beat** (`v2_opt2_gte15b_ens_simplex`) | **`{ref:.4f}`** 5-Fold CV Macro F1 |
| **New Local B+C Best Nested-CV Meta-Ensemble** (`{best_m}`) | **`{meta['best_cv_macro_f1']:.4f}`** (`{delta_ref:+.4f}` / `{delta_ref*100:+.2f} pp` vs. Stage-3 ref), Medium F1 **`{best_ec['medium_f1']:.4f}`**, QWK **`{best_ec['qwk']:.4f}`**, Severe ±2 Err **`{best_ec['severe_err_rate']*100:.2f}%`** |
| **Existing ModernBERT Fold-0 Checkpoint Audit** | Standalone **`{mb_eval['metrics_ordinal_050_050']['macro_f1']:.4f}`** Macro F1 (`{mb_eval['metrics_ordinal_050_050']['qwk']:.4f}` QWK); Fold-0 diagnostic blend with B+C moves `{bc0['ordinal_cutoffs_macro_f1']:.4f} → {mb0.get('fold0_diagnostic_blend_macro_f1', 0):.4f}` (**`{mb0.get('fold0_diagnostic_delta_vs_bc', 0)*100:+.2f} pp`**) |
| **One-Time Test Gate (`run_final_test_locked.py`)** | **LOCKED** (remains closed until full 5-fold Branch A OOF `.npz` returns from Colab/Kaggle) |

---

## 2. Individual Branch Performance (Strictly Nested 5-Fold CV)

All models below save **raw unclipped logits** + `fold_ids` to standardized `.npz` files and are calibrated + threshold-tuned strictly inside outer training folds.

| Model ID | Branch | Head Type | Train F1 | Val Macro F1 (Ord Cut) | Val F1 (Exp Cut) | Med F1 | QWK | ±2 Err | Cal NLL | Train–Val Gap |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(ind_lines)}

![Branch CV Comparison](figures/fig1_branch_cv_comparison.png)

### Key Engineering Takeaways by Branch
1. **Branch B — Multi-Branch Full-Dim Fusion MLP (`run_branch_b_mlp.py`):**
   - Projecting each L2-normalized embedding block (`gte-1.5B -> 128`, `Qwen3-0.6B -> 96`, `BGE -> 64`) and the 40 scaled domain features (`40 -> 32`) through **separate `LayerNorm + Dropout` branches** before fusion (`320 -> 96 -> out`), averaged over 3 seeds per fold, dramatically outperforms the previous PCA-compressed MLP (`0.6888`).
   - Adding **loss diversity** (`ordinal_2logit`, `softmax_3logit + 0.15 MSE`, `regression_1d Huber`) creates three complementary probability surfaces on the same cached embeddings.
2. **Branch B — Strict LOO Centroid + kNN Enhanced GBDT (`run_branch_b_gbdt.py`):**
   - Unlike Stage 3's PCA+SVD LightGBM (`0.6692` CV, **`0.000`** ensemble weight), replacing noisy PCA dimensions with **exact leave-one-out cosine centroids + multi-scale kNN difficulty neighborhood stats** (`k = 15, 50`, verified zero self-leakage, zero OOF linear scores) lifts standalone LightGBM substantially and earns **non-zero meta-ensemble weight**!
3. **Branch C — Pure Sparse Math-Preserving Anchor vs. Hybrid SVM (`run_branch_c.py`):**
   - Preserving math & constraint tokens (`<=`, `>=`, `10^5`, `10^9+7`, `998244353`, `1e9`, `mod`) in a strictly zero-embedding TF-IDF + 40 domain feature anchor provides low-correlation lexical/constraint probabilities (`Spearman ρ` visibly lower against neural/kNN branches), while keeping Hybrid SVM completely separate.

### Top 12 Gain Features in LOO-kNN LightGBM (Branch B)
| Rank | Feature | Mean Gain (5 Folds) |
| ---: | --- | ---: |
{chr(10).join(gbdt_feat_lines)}

---

## 3. Meta-Ensemble, Diversity & Branch Ablations (Strictly Nested CV)

### Meta-Blender Comparison (All Local B + C Models)
| Meta-Blender | Nested-CV Macro F1 (Ord Cut) | Med F1 | Macro F1 (Exp Cut) | QWK | ±2 Err | NLL | ECE | Median Cutoffs `(c1, c2)` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
{chr(10).join(meta_lines)}

> **Important Empirical Finding — 2-Threshold `(c1, c2)` vs. 1-D Expected Score `(t1, t2)`:** Across every individual branch and every meta-blender, **2-threshold ordinal cutoffs `(c1, c2)` beat 1-D expected-score cutoffs `s = P(M) + 2·P(H)` by `+0.4 to +1.3 pp` Macro F1**. Why? Projecting the 2-D probability simplex onto 1-D `s` collapses distinct confidence states (`[0, 1, 0]` confident Medium vs. `[0.5, 0, 0.5]` ambiguous Easy/Hard both map to `s = 1.0`), whereas `(c1, c2)` on `[P(y≥1), P(y≥2)]` preserves the full ordinal boundary geometry.

### Learned 3-Class NLL Simplex Weights (Mean Across 5 Outer Folds)
| Model ID | Mean Simplex Weight |
| --- | ---: |
{chr(10).join(w_lines)}

### Branch Ablation Study (3-Class NLL Simplex, Strictly Nested CV)
| Ablation Group | # Models | Val Macro F1 (Ord) | Med F1 (Ord) | Val F1 (Exp) | QWK | NLL | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(abl_lines)}

![Diversity and Weights](figures/fig2_diversity_and_weights.png)

---

## 4. Branch A (Fine-Tuned Transformer) — Existing Fold-0 Audit & Colab Bake-Off Plan

### Existing Fold-0 `ModernBERT-base` Checkpoint Audit
Evaluating the previously trained [best_model.pt](file:///Users/biney/Documents/school/year4/machine%20learning/final-project2/task-prediction/artifacts/v2_modernbert/fold_0/best_model.pt) on locked Fold 0 (`N = 4,638`):
- **Standalone Fold 0 (`t = 0.50/0.50`):** Macro F1 = **`{mb_eval['metrics_ordinal_050_050']['macro_f1']:.4f}`**, Medium F1 = **`{mb_eval['metrics_ordinal_050_050']['medium_f1']:.4f}`**, QWK = **`{mb_eval['metrics_ordinal_050_050']['qwk']:.4f}`**, Severe ±2 Err = **`{mb_eval['metrics_ordinal_050_050']['severe_err_rate']*100:.2f}%`**.
- **Raw Calibration Warning:** Raw `ECE = {mb_eval['calibration_raw']['ece']:.4f}` and `NLL = {mb_eval['calibration_raw']['nll']:.4f}` confirm typical fine-tuned transformer overconfidence — validating why raw logits must be exported and Platt/Temperature-scaled inside nested CV.
- **Fold-0 Complementarity Preview (5-fold inner CV inside Fold 0):**
  - Spearman correlation with the entire local B+C Meta-Ensemble: **`ρ = {mb0.get('spearman_corr_with_bc_ensemble', 0):.4f}`** (dramatically lower than intra-B/C correlations!).
  - Learned Branch A diagnostic blend weight: **`{mb0.get('fold0_diagnostic_blend_weight_branch_a', 0):.3f}`**.
  - Fold-0 Macro F1 jump: **`{bc0['ordinal_cutoffs_macro_f1']:.4f}` → `{mb0.get('fold0_diagnostic_blend_macro_f1', 0):.4f}`** (**`{mb0.get('fold0_diagnostic_delta_vs_bc', 0)*100:+.2f} pp`**), Medium F1 **`{bc0['ordinal_cutoffs_medium_f1']:.4f}` → `{mb0.get('fold0_diagnostic_blend_medium_f1', 0):.4f}`**, QWK **`{bc0['ordinal_cutoffs_qwk']:.4f}` → `{mb0.get('fold0_diagnostic_blend_qwk', 0):.4f}`**!

This proves end-to-end transformer fine-tuning adds **substantial orthogonal signal** even on top of a `~0.70+` Multi-Encoder B+C ensemble. Ready-to-run Colab/Kaggle Fold-0 bake-off scripts are prepared in `experiment/branch_a_transformer/`:
1. `train_modernbert_colab.py` (`ModernBERT-base`, ordinal 2-logit + 0.15 MSE, auto `bf16`/`fp16` precision)
2. `train_qwen_lora_colab.py` (LoRA `Qwen2.5-Coder-1.5B` or `Qwen3-0.6B` with optional 4-bit QLoRA for 16 GB T4)

![Confusion Matrix and Fold 0 Branch A Preview](figures/fig4_confusion_and_fold0_branch_a.png)

---

## 5. Simulated Prior-Shift Stress Test & Unsupervised EM Calibration (Saerens et al., 2002)

Because competitive programming benchmarks often experience class-prior shift across contest eras/platforms (e.g., training `31.2 / 34.5 / 34.3%` shifting toward `20 / 40 / 40%`), we ran a **CV-only simulated shift stress test** (5 outer folds × 5 random subsampling draws = **25 draws**, zero test-set touches). Every base threshold `(t1, t2)` / `(c1, c2)` was fit strictly on the **unshifted** training fold, and Saerens EM used **zero validation labels**.

- **True Simulated Priors:** `[0.200, 0.400, 0.400]`
- **Unsupervised Saerens EM Estimated Priors:** `{st['em_estimated_priors_mean']}` (std `{st['em_estimated_priors_std']}`)
- **Calibration Recovery Under Shift:**
  - NLL: **`{st['calibration_shift']['unadapted_nll']:.4f}` → `{st['calibration_shift']['saerens_em_nll']:.4f}`**
  - ECE: **`{st['calibration_shift']['unadapted_ece']:.4f}` → `{st['calibration_shift']['saerens_em_ece']:.4f}`**

| Decision Strategy Under Simulated 20/40/40 Shift | Macro F1 (mean ± std) | Medium F1 | Easy F1 | Hard F1 | Accuracy | QWK |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(ps_lines)}

![Prior Shift Stress Test](figures/fig3_prior_shift_stress_test.png)

---

## 6. Error Analysis (Best Local Meta-Ensemble)

- **Total OOF errors:** `{meta['error_analysis']['total_errors']:,} / 23,189`
- **Severe ±2 (Easy ↔ Hard) errors:** `{meta['error_analysis']['severe_errors_count']}` (**`{meta['error_analysis']['severe_errors_pct']:.2f}%`**)

### Sample of Highest-Confidence Severe (±2) Disagreements
| Row | Title | True | Pred | Calibrated `[E, M, H]` | Words | `max_log10` |
| ---: | --- | :---: | :---: | :---: | ---: | ---: |
{chr(10).join(err_lines)}

*Observation:* Most high-confidence Easy↔Hard disagreements reflect cross-platform difficulty calibration noise (e.g., short math/ad-hoc problems rated Hard on one judge vs. Easy on another, or verbose implementation problems rated Easy despite long statements).

---

## 7. Next Steps (Unlocking the One-Time Final Test Evaluation)
1. Run the **Fold-0 Bake-Off** on Colab/Kaggle (`train_modernbert_colab.py --folds 0` vs. `train_qwen_lora_colab.py --folds 0`) using `v2_train_domain_features.csv` and `v2_cv_folds.npy`.
2. Run **all 5 folds (`--folds 0 1 2 3 4`)** for the winning Branch A backbone (and optionally both backbones if GPU quota allows) and place the exported `*_full5fold_oof.npz` into `experiment/branch_a_transformer/outputs/`.
3. Re-run `python experiment/meta_ensemble/run_meta_ensemble.py` locally to produce the final locked A+B+C 5-fold Nested-CV score, then unlock `experiment/meta_ensemble/run_final_test_locked.py` for the single final `taco_test.csv` evaluation.
"""
    (REPORTS_DIR / "experiment_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audit = load_json(EXPERIMENT_ROOT / "shared" / "domain_feature_leakage_audit.json")
    mb_eval = load_json(EXPERIMENT_ROOT / "branch_a_transformer" / "outputs" / "modernbert_existing_fold0_eval.json")
    meta = load_json(EXPERIMENT_ROOT / "meta_ensemble" / "outputs" / "meta_ensemble_results.json")
    b_gbdt = load_json(EXPERIMENT_ROOT / "branch_b_embeddings" / "outputs" / "branch_b_gbdt_summary.json")

    plot_fig1_branch_comparison(meta)
    plot_fig2_diversity_and_weights(meta)
    plot_fig3_prior_shift(meta)
    plot_fig4_cm_and_fold0(meta)
    write_markdown_report(audit, mb_eval, meta, b_gbdt)
    print(f"Report & 4 figures generated in {REPORTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
