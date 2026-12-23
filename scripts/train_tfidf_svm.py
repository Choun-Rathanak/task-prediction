"""E4: compare SVMs on balanced 3-class splits from saved E2 TF-IDF features (no vectorizer refit)."""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from sklearn.svm import LinearSVC, SVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASS_ORDER = ["easy", "medium", "hard"]
CLASS_DISPLAY_NAMES = ["Easy", "Medium", "Hard"]
LABELS = [0, 1, 2]
SPLIT_MAX_PER_CLASS = {"train": 4000, "val": 500, "test": 500}
LINEAR_C_GRID = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.0, 10.0)


def evaluate(y_true, y_pred):
    """One definition of every metric, reused for all baselines and models."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    p, r, f, support = precision_recall_fscore_support(
        yt, yp, labels=LABELS, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=LABELS, average="weighted", zero_division=0)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASS_ORDER)
        },
        "confusion_matrix": confusion_matrix(yt, yp, labels=LABELS).tolist(),
        "ordinal_mae": float(mean_absolute_error(yt, yp)),
        "adjacent_accuracy": float(np.mean(np.abs(yt - yp) <= 1)),
        "qwk": float(cohen_kappa_score(yt, yp, labels=LABELS, weights="quadratic")),
    }


def build_performance_table(model_result):
    """Return a Training/Validation/Testing summary DataFrame matching the E3/E4 report table."""
    split_labels = [("train", "Training"), ("val", "Validation"), ("test", "Testing")]
    rows = []
    for split_key, split_name in split_labels:
        m = model_result[split_key]["metrics"]
        rows.append(
            {
                "Dataset": split_name,
                "Accuracy": m["accuracy"],
                "Macro Precision": m["macro_precision"],
                "Macro Recall": m["macro_recall"],
                "Macro F1": m["macro_f1"],
                "Weighted F1": m["weighted_f1"],
            }
        )
    return pd.DataFrame(rows)


def format_markdown_performance_table(perf_df):
    """Format a performance DataFrame as a GitHub-flavored Markdown table."""
    lines = [
        "| Dataset | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in perf_df.iterrows():
        lines.append(
            f"| {r['Dataset']} | {r['Accuracy']:.4f} | {r['Macro Precision']:.4f} | "
            f"{r['Macro Recall']:.4f} | {r['Macro F1']:.4f} | {r['Weighted F1']:.4f} |"
        )
    return "\n".join(lines)


def load_features(features_dir, seed=42):
    """Load saved E2 TF-IDF matrices and build strictly balanced 3-class splits (4,000/500/500 per class)."""
    features_dir = Path(features_dir)
    with (PROJECT_ROOT / "data/processed/label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    label_to_id = {c: i for i, c in enumerate(CLASS_ORDER)}
    assert mapping["label_to_id"] == label_to_id, (
        f"Expected 3-class label_mapping.json {label_to_id}, got {mapping['label_to_id']}"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        vectorizer = joblib.load(features_dir / "tfidf_vectorizer.joblib")
    names = vectorizer.get_feature_names_out()

    x = {}
    y = {}
    for split_name in ("train", "val", "test"):
        x_raw = sparse.load_npz(features_dir / f"X_{split_name}_tfidf.npz").tocsr()
        y_raw = np.load(features_dir / f"y_{split_name}.npy", allow_pickle=True)
        y_str = np.char.lower(np.char.strip(np.asarray(y_raw, dtype=str)))
        assert x_raw.shape[0] == len(y_str) and x_raw.shape[1] == len(names)

        max_per_class = SPLIT_MAX_PER_CLASS[split_name]
        rng = np.random.default_rng(seed)
        selected_parts = []
        for cls_name in CLASS_ORDER:
            cls_idx = np.flatnonzero(y_str == cls_name)
            assert len(cls_idx) >= max_per_class, (
                f"{split_name}: class '{cls_name}' has {len(cls_idx)} rows, fewer than {max_per_class}"
            )
            if len(cls_idx) > max_per_class:
                chosen = np.sort(rng.choice(cls_idx, size=max_per_class, replace=False))
            else:
                chosen = cls_idx
            selected_parts.append(chosen)

        kept_idx = np.sort(np.concatenate(selected_parts))
        x[split_name] = x_raw[kept_idx]
        y[split_name] = np.array([label_to_id[c] for c in y_str[kept_idx]], dtype=int)
        assert set(y[split_name].tolist()) == set(LABELS)
        for k in LABELS:
            assert int((y[split_name] == k).sum()) == max_per_class

    return x, y, names


def fit_timed(model, x, y):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    seconds = time.perf_counter() - start
    convergence_warnings = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    n_iter = np.atleast_1d(getattr(model, "n_iter_", []))
    converged = not convergence_warnings and (
        not n_iter.size or bool(np.all(n_iter < model.max_iter))
    )
    return seconds, converged, convergence_warnings, n_iter.tolist()


def predict_timed(model, x):
    start = time.perf_counter()
    pred = model.predict(x)
    return pred, time.perf_counter() - start


def plot_grid(grid, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    for weight, group in grid.sort_values("C").groupby("class_weight_label"):
        ax.plot(group["C"], group["val_macro_f1"], marker="o", label=weight)
    ax.set(
        xscale="log",
        xlabel="C",
        ylabel="Validation Macro F1",
        title="Balanced 3-Class LinearSVC Validation Grid",
    )
    ax.legend(title="class_weight")
    fig.tight_layout()
    fig.savefig(out_dir / "val_macro_f1_by_c.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrix, out_dir):
    counts = np.asarray(matrix)
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    tick_labels = [f"{name} ({idx})" for idx, name in enumerate(CLASS_DISPLAY_NAMES)]
    for ax, data, fmt, title in zip(
        axes, (counts, normalized), ("d", ".2%"), ("Counts (500/Class)", "Row Normalized Recall")
    ):
        image = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set(title=title, xlabel="Predicted Class", ylabel="True Class")
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(tick_labels, rotation=0)
        ax.set_yticklabels(tick_labels)
        for i in LABELS:
            for j in LABELS:
                ax.text(
                    j,
                    i,
                    format(data[i, j], fmt),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if data[i, j] > data.max() / 2 else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_test.png", dpi=160)
    plt.close(fig)


def model_scores(model, x, y, splits):
    out = {}
    for s in splits:
        pred, seconds = predict_timed(model, x[s])
        out[s] = {"metrics": evaluate(y[s], pred), "inference_seconds": seconds}
    return out


def write_summary(result, path):
    """Write report-ready values from the saved balanced 3-class experiment only."""
    best = result["best_hyperparameters"]
    rbf = result["rbf"]
    linear_perf = build_performance_table(result["linear"])
    cm = np.asarray(result["linear"]["test"]["metrics"]["confusion_matrix"])
    pairs = [
        (int(cm[i, j]), CLASS_DISPLAY_NAMES[i], CLASS_DISPLAY_NAMES[j])
        for i in LABELS
        for j in LABELS
        if i != j
    ]
    pairs.sort(reverse=True)

    cw_str = "None" if best["class_weight"] is None else best["class_weight"]
    total_grid = len(result["grid_results"])
    converged_grid = sum(bool(g["converged"]) for g in result["grid_results"])

    lines = [
        "# E4 — TF-IDF + SVM (Balanced 3-Class: Easy / Medium / Hard)",
        "",
        "Saved E2 title + description TF-IDF features filtered & balanced to 3 classes "
        "(Easy=0, Medium=1, Hard=2); train/validation/test = "
        + "/".join(str(result["split_sizes"][s]) for s in ("train", "val", "test"))
        + " (4,000 / 500 / 500 per class).",
        f"Selection: validation Macro F1, then Weighted F1, then smaller C, then class_weight=None. Seed: {result['seed']}.",
        f"Selected Balanced 3-Class Linear SVM: LinearSVC(class_weight={cw_str}, C={best['C']}, max_iter={best['max_iter']}).",
        f"Convergence: {converged_grid}/{total_grid} grid configurations converged.",
        "",
        f"### Selected Balanced 3-Class Linear SVM (class_weight={cw_str}, C={best['C']}) Performance Table",
        "",
        format_markdown_performance_table(linear_perf),
        "",
    ]

    if rbf["status"] == "completed":
        rbf_perf = build_performance_table(rbf)
        rbf_cw = "None" if rbf.get("class_weight") is None else rbf["class_weight"]
        delta = rbf["val"]["metrics"]["macro_f1"] - result["linear"]["val"]["metrics"]["macro_f1"]
        lines.extend(
            [
                f"### Selected Balanced 3-Class RBF SVM (class_weight={rbf_cw}, C={rbf['best_C']}, {rbf['feature_space']}) Performance Table",
                "",
                format_markdown_performance_table(rbf_perf),
                "",
                f"RBF validation Macro F1 difference vs LinearSVC: {delta:+.4f} "
                f"(RBF fit {rbf['training_seconds']:.2f}s vs LinearSVC {result['linear']['training_seconds']:.2f}s).",
                "",
            ]
        )
    else:
        lines.extend([f"RBF: skipped — {rbf['reason']}.", ""])

    lines.extend(
        [
            "Validation context: "
            + "; ".join(
                f"{name} macro-F1={entry['val']['metrics']['macro_f1']:.4f}, "
                f"accuracy={entry['val']['metrics']['accuracy']:.4f}"
                for name, entry in result["baselines"].items()
            )
            + ".",
            "Most frequent LinearSVC test confusions: "
            + "; ".join(
                f"{actual} → {predicted}: {count}" for count, actual, predicted in pairs[:3]
            )
            + ".",
            "Feature caution: leading positive terms should be checked for source/format cues; "
            "a high coefficient does not show a causal difficulty signal.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_experiment(features_dir, out_dir, seed=42, run_rbf=False):
    """Fit on balanced 3-class train, select with val, evaluate each final model on test once."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y, names = load_features(features_dir, seed=seed)

    rows = []
    for c in LINEAR_C_GRID:
        for weight in (None, "balanced"):
            max_iter = 10000
            while True:
                model = LinearSVC(
                    C=c, class_weight=weight, max_iter=max_iter, random_state=seed
                )
                seconds, converged, notices, iterations = fit_timed(model, x["train"], y["train"])
                if converged or max_iter >= 50000:
                    break
                max_iter = 50000
            train_pred, _ = predict_timed(model, x["train"])
            val_pred, infer = predict_timed(model, x["val"])
            train_metric = evaluate(y["train"], train_pred)
            val_metric = evaluate(y["val"], val_pred)
            cw_label = "None" if weight is None else str(weight)
            rows.append(
                {
                    "C": c,
                    "class_weight": weight,
                    "class_weight_label": cw_label,
                    "max_iter": max_iter,
                    "converged": converged,
                    "n_iter": iterations,
                    "warnings": notices,
                    "train_seconds": seconds,
                    "val_inference_seconds": infer,
                    "train_accuracy": train_metric["accuracy"],
                    "train_macro_f1": train_metric["macro_f1"],
                    **{
                        f"val_{k}": val_metric[k]
                        for k in (
                            "accuracy",
                            "macro_precision",
                            "macro_recall",
                            "macro_f1",
                            "weighted_f1",
                            "adjacent_accuracy",
                            "qwk",
                        )
                    },
                }
            )
            print(
                f"Linear C={c}, weight={cw_label}: "
                f"train_macro_f1={train_metric['macro_f1']:.4f}, "
                f"val_macro_f1={val_metric['macro_f1']:.4f}, "
                f"val_acc={val_metric['accuracy']:.4f}, converged={converged}",
                flush=True,
            )

    rows.sort(
        key=lambda row: (
            -row["val_macro_f1"],
            -row["val_weighted_f1"],
            -row["val_qwk"],
            row["C"],
            0 if row["class_weight"] is None else 1,
        )
    )
    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "val_grid_results.csv", index=False)
    plot_grid(grid, out_dir)

    best = rows[0]
    if not best["converged"]:
        raise RuntimeError("Selected LinearSVC configuration did not converge")

    linear = LinearSVC(
        C=best["C"],
        class_weight=best["class_weight"],
        max_iter=best["max_iter"],
        random_state=seed,
    )
    linear_time, linear_ok, linear_warn, _ = fit_timed(linear, x["train"], y["train"])
    if not linear_ok:
        raise RuntimeError(f"Final LinearSVC refit did not converge: {linear_warn}")
    joblib.dump(linear, out_dir / "svm_best.joblib")

    linear_scores = model_scores(linear, x, y, ("train", "val"))
    linear_scores["training_seconds"] = linear_time
    test_pred, test_infer = predict_timed(linear, x["test"])
    linear_scores["test"] = {
        "metrics": evaluate(y["test"], test_pred),
        "inference_seconds": test_infer,
    }
    (out_dir / "classification_report_test.txt").write_text(
        classification_report(
            y["test"],
            test_pred,
            labels=LABELS,
            target_names=[f"{n} ({i})" for i, n in enumerate(CLASS_DISPLAY_NAMES)],
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    plot_confusion(linear_scores["test"]["metrics"]["confusion_matrix"], out_dir)

    linear_perf_df = build_performance_table(linear_scores)
    linear_perf_df.to_csv(out_dir / "final_train_val_test_metrics_3class_balanced.csv", index=False)

    top_features = {}
    for i, name in enumerate(CLASS_ORDER):
        indices = np.argsort(linear.coef_[i])[-20:][::-1]
        top_features[name] = [
            {"term": str(names[j]), "weight": float(linear.coef_[i, j])} for j in indices
        ]

    baselines = {}
    for name, model in (
        ("majority", DummyClassifier(strategy="most_frequent")),
        ("logistic_regression", LogisticRegression(max_iter=10000, random_state=seed)),
    ):
        start = time.perf_counter()
        model.fit(x["train"], y["train"])
        baselines[name] = model_scores(model, x, y, ("val",))
        baselines[name]["training_seconds"] = time.perf_counter() - start

    rbf = {"status": "skipped", "reason": "--run-rbf was not provided"}
    if run_rbf:
        rng = np.random.default_rng(seed)
        pilot_indices = rng.choice(len(y["train"]), size=min(2000, len(y["train"])), replace=False)
        pilot = SVC(C=1, gamma="scale", class_weight=best["class_weight"])
        start = time.perf_counter()
        pilot.fit(x["train"][pilot_indices], y["train"][pilot_indices])
        pilot_seconds = time.perf_counter() - start
        full_estimate = pilot_seconds * (len(y["train"]) / len(pilot_indices)) ** 2
        rbf = {
            "status": "running",
            "pilot_rows": len(pilot_indices),
            "pilot_seconds": pilot_seconds,
            "full_fit_estimate_seconds": full_estimate,
        }
        try:
            if full_estimate > 180:
                start = time.perf_counter()
                svd = TruncatedSVD(n_components=300, n_iter=5, random_state=seed)
                x_rbf = {
                    "train": svd.fit_transform(x["train"]),
                    "val": svd.transform(x["val"]),
                    "test": svd.transform(x["test"]),
                }
                svd_seconds = time.perf_counter() - start
                rbf.update(
                    {
                        "feature_space": "300-component TruncatedSVD fit on train only",
                        "svd_seconds": svd_seconds,
                    }
                )
            else:
                svd = None
                x_rbf = x
                rbf["feature_space"] = "original sparse TF-IDF"
            candidates = []
            for c in (1, 10):
                model = SVC(C=c, gamma="scale", class_weight=best["class_weight"])
                start = time.perf_counter()
                model.fit(x_rbf["train"], y["train"])
                train_seconds = time.perf_counter() - start
                pred, infer = predict_timed(model, x_rbf["val"])
                metric = evaluate(y["val"], pred)
                candidates.append(
                    {
                        "C": c,
                        "training_seconds": train_seconds,
                        "val_inference_seconds": infer,
                        "val_metrics": metric,
                        "model": model,
                    }
                )
                print(
                    f"RBF C={c}: val_macro_f1={metric['macro_f1']:.4f}, "
                    f"val_acc={metric['accuracy']:.4f}",
                    flush=True,
                )
            candidates.sort(
                key=lambda v: (
                    -v["val_metrics"]["macro_f1"],
                    -v["val_metrics"]["weighted_f1"],
                    -v["val_metrics"]["qwk"],
                    v["C"],
                )
            )
            selected = candidates[0]
            train_pred, train_infer = predict_timed(selected["model"], x_rbf["train"])
            pred, infer = predict_timed(selected["model"], x_rbf["test"])
            rbf.update(
                {
                    "status": "completed",
                    "best_C": selected["C"],
                    "class_weight": best["class_weight"],
                    "grid": [
                        {k: v for k, v in item.items() if k != "model"} for item in candidates
                    ],
                    "train": {
                        "metrics": evaluate(y["train"], train_pred),
                        "inference_seconds": train_infer,
                    },
                    "val": {
                        "metrics": selected["val_metrics"],
                        "inference_seconds": selected["val_inference_seconds"],
                    },
                    "test": {
                        "metrics": evaluate(y["test"], pred),
                        "inference_seconds": infer,
                    },
                    "training_seconds": selected["training_seconds"],
                }
            )
            joblib.dump({"svd": svd, "svc": selected["model"]}, out_dir / "rbf_best.joblib")
        except (MemoryError, ValueError) as exc:
            rbf.update({"status": "skipped", "reason": f"RBF computation failed: {exc}"})

    result = {
        "experiment": "E4_TFIDF_SVM_3Class_Balanced",
        "seed": seed,
        "class_names": CLASS_ORDER,
        "split_sizes": {s: len(y[s]) for s in y},
        "selection": "validation Macro F1, then Weighted F1, then QWK, then smaller C, then class_weight=None",
        "best_hyperparameters": {
            "C": best["C"],
            "class_weight": best["class_weight"],
            "max_iter": best["max_iter"],
        },
        "grid_results": rows,
        "linear": linear_scores,
        "rbf": rbf,
        "baselines": baselines,
        "top_positive_features": top_features,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_summary(result, PROJECT_ROOT / "results/e4_tfidf_svm_summary.md")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir", type=Path, default=PROJECT_ROOT / "data/features/tfidf"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "data/models/tfidf_svm"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-rbf",
        action="store_true",
        help="Run timed RBF pilot and, if needed, train-only SVD + RBF",
    )
    args = parser.parse_args()
    result = run_experiment(args.features_dir, args.out_dir, args.seed, args.run_rbf)
    print("Best:", result["best_hyperparameters"], "RBF:", result["rbf"]["status"])


if __name__ == "__main__":
    main()
