"""Audit domain features for leakage AND evaluate existing Fold-0 ModernBERT checkpoint.

Reconstructs the exact Constraint-Aware Prompt from notebook 12
(``notebooks/12_step7_v2_finetune_ordinal_transformer.ipynb``), runs inference on
locked Fold 0 (N = 4,638), and saves standardized raw logits + fold IDs to
``experiment/branch_a_transformer/outputs/modernbert_existing_fold0_oof.npz``.

STRICT GUARDRAIL: Never reads or touches ``taco_test.csv``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
TASK_PREDICTION_ROOT = EXPERIMENT_ROOT.parent
if str(TASK_PREDICTION_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_PREDICTION_ROOT))

from experiment.shared.data import (  # noqa: E402
    ARTIFACTS_DIR,
    audit_domain_features_leakage,
    load_experiment_training_bundle,
)
from experiment.shared.metrics_and_calibration import (  # noqa: E402
    compute_metrics,
    compute_multiclass_calibration_metrics,
    ordinal_logits_to_probs,
    predict_ordinal_cutoffs,
    probs_3_to_expected_score,
)
from experiment.shared.schema import BranchOOFArtifact, save_oof_artifact  # noqa: E402
from src.v2_cv_harness import load_v2_training_data  # noqa: E402

MODEL_NAME = "answerdotai/ModernBERT-base"
MAX_LENGTH = 1024
CKPT_PATH = ARTIFACTS_DIR / "v2_modernbert" / "fold_0" / "best_model.pt"
OUT_DIR = EXPERIMENT_ROOT / "branch_a_transformer" / "outputs"
AUDIT_PATH = EXPERIMENT_ROOT / "shared" / "domain_feature_leakage_audit.json"

MD_FENCE_STRIP_RE = re.compile(r"```[a-zA-Z0-9_+#.-]*")
MD_INLINE_BACKTICK_RE = re.compile(r"`([^`]*)`")
SECTION_HEADER_STRIP_RE = re.compile(r"\s*-{5,}[^-\n]{0,60}-{5,}\s*")
DASH_RULE_STRIP_RE = re.compile(r"(?:^|\s)-{5,}(?:\s|$)")
WHITESPACE_RE = re.compile(r"\s+")


def strip_markdown_proxies(text: object) -> str:
    if pd.isna(text):
        return ""
    s = str(text)
    s = MD_FENCE_STRIP_RE.sub(" ", s)
    s = s.replace("```", " ")
    s = MD_INLINE_BACKTICK_RE.sub(r"\1", s)
    s = s.replace("`", "")
    s = SECTION_HEADER_STRIP_RE.sub(" ", s)
    s = DASH_RULE_STRIP_RE.sub(" ", s)
    return WHITESPACE_RE.sub(" ", s).strip()


def format_mod_clue(has_1e9_7: float, has_998: float, mod_wc: float) -> str:
    if has_1e9_7 > 0 and has_998 > 0:
        return "Yes (1e9+7, 998244353)"
    if has_1e9_7 > 0:
        return "Yes (1e9+7)"
    if has_998 > 0:
        return "Yes (998244353)"
    if mod_wc > 0:
        return "Yes"
    return "No"


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. Domain Feature Leakage Audit ===", flush=True)
    audit = audit_domain_features_leakage()
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    assert audit["status"] == "PASSED_ZERO_LEAKAGE", "Domain feature audit failed!"

    print("\n=== 2. Evaluating Existing ModernBERT Fold-0 Checkpoint ===", flush=True)
    assert CKPT_PATH.exists(), f"Checkpoint missing: {CKPT_PATH}"
    bundle = load_experiment_training_bundle(include_interactions=True)
    folds = bundle["folds"]
    y = bundle["y"]
    n_total = len(y)
    va_idx = np.where(folds == 0)[0]

    # Load raw merged_df from v2_cv_harness to build the EXACT notebook-12 prompt
    merged_df, _ = load_v2_training_data(load_bge=False, extract_numeric=True)
    assert len(merged_df) == n_total
    assert np.array_equal(merged_df["y_3class"].to_numpy(dtype=np.int32), y)

    sub_df = merged_df.iloc[va_idx]
    prompts = []
    for title_s, desc_s, max_p10, m1, m2, mwc, sio_lines in zip(
        sub_df["title"].map(strip_markdown_proxies),
        sub_df["description"].map(strip_markdown_proxies),
        sub_df["max_power_of_10"],
        sub_df["has_mod_1e9_7"],
        sub_df["has_mod_998244353"],
        sub_df["mod_word_count"],
        sub_df["avg_input_lines"],
    ):
        has_mod_str = format_mod_clue(m1, m2, mwc)
        prompts.append(
            f"Title: {title_s} | MaxBound: 10^{int(max_p10)} | Mod: {has_mod_str} | "
            f"SampleLines: {sio_lines:.1f}\n{desc_s}"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    raw_enc = tokenizer(prompts, add_special_tokens=True, truncation=False, padding=False)
    input_ids_list = [
        ids if len(ids) <= MAX_LENGTH else (ids[: MAX_LENGTH - 1] + [ids[-1]])
        for ids in raw_enc["input_ids"]
    ]
    lengths = np.array([len(x) for x in input_ids_list], dtype=np.int32)
    order = np.argsort(lengths)  # length-grouped batching minimizes padding waste!

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=2, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(cfg)
    state_dict = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    pad_id = int(tokenizer.pad_token_id)
    batch_size = 32
    val_logits_sorted = np.zeros((len(va_idx), 2), dtype=np.float32)

    t_inf = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_ord = order[start : start + batch_size]
            seqs = [input_ids_list[i] for i in batch_ord]
            max_l = max(len(s) for s in seqs)
            if max_l % 8 != 0:
                max_l = min(MAX_LENGTH, max_l + (8 - max_l % 8))
            bs = len(seqs)
            inp = torch.full((bs, max_l), pad_id, dtype=torch.long)
            attn = torch.zeros((bs, max_l), dtype=torch.long)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[b, : len(s)] = 1
            out = model(input_ids=inp.to(device), attention_mask=attn.to(device)).logits
            val_logits_sorted[start : start + bs] = out.detach().cpu().float().numpy()
            if (start // batch_size) % 30 == 0 or start + bs >= len(order):
                elapsed = time.perf_counter() - t_inf
                print(f"  [ModernBERT Fold 0] {start + bs}/{len(order)} ({elapsed:.1f}s)", flush=True)

    # Unsort back to Fold-0 order
    val_logits = np.zeros((len(va_idx), 2), dtype=np.float32)
    val_logits[order] = val_logits_sorted

    # Scatter into full N-row arrays with eval_mask = (folds == 0)
    full_logits = np.full((n_total, 2), np.nan, dtype=np.float32)
    full_probs3 = np.full((n_total, 3), np.nan, dtype=np.float32)
    full_pge = np.full((n_total, 2), np.nan, dtype=np.float32)

    p_ge_val, probs3_val, raw_viol_pct = ordinal_logits_to_probs(val_logits)
    full_logits[va_idx] = val_logits
    full_probs3[va_idx] = probs3_val.astype(np.float32)
    full_pge[va_idx] = p_ge_val.astype(np.float32)

    y_va = y[va_idx]
    m_def50 = compute_metrics(y_va, predict_ordinal_cutoffs(p_ge_val, 0.50, 0.50))
    m_argmax = compute_metrics(y_va, probs3_val.argmax(axis=1))
    cal = compute_multiclass_calibration_metrics(probs3_val, y_va)

    inf_sec = time.perf_counter() - t_inf
    summary = {
        "model_id": "modernbert_existing_fold0",
        "checkpoint_path": str(CKPT_PATH),
        "fold": 0,
        "n_val": int(len(va_idx)),
        "device": str(device),
        "inference_sec": round(inf_sec, 2),
        "ms_per_sample": round(inf_sec * 1000.0 / len(va_idx), 2),
        "raw_monotonicity_viol_pct": round(raw_viol_pct, 4),
        "metrics_ordinal_050_050": m_def50,
        "metrics_3class_argmax": m_argmax,
        "calibration_raw": cal,
        "expected_score_mean_by_class": {
            "Easy": round(float(probs_3_to_expected_score(probs3_val)[y_va == 0].mean()), 4),
            "Medium": round(float(probs_3_to_expected_score(probs3_val)[y_va == 1].mean()), 4),
            "Hard": round(float(probs_3_to_expected_score(probs3_val)[y_va == 2].mean()), 4),
        },
        "total_sec": round(time.perf_counter() - t0, 2),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_oof_artifact(
        OUT_DIR / "modernbert_existing_fold0_oof.npz",
        BranchOOFArtifact(
            model_id="modernbert_existing_fold0",
            branch="branch_a",
            head_type="ordinal_2logit",
            oof_logits=full_logits,
            oof_probs_3class=full_probs3,
            oof_p_ge=full_pge,
            fold_ids=folds,
            eval_mask=(folds == 0),
            y_true=y,
            train_macro_f1=float("nan"),
            metadata=summary,
        ),
    )
    (OUT_DIR / "modernbert_existing_fold0_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Existing ModernBERT Fold-0 Results ===", flush=True)
    print(f"Ordinal (0.50/0.50): Acc={m_def50['accuracy']:.4f} | Macro F1={m_def50['macro_f1']:.4f} | "
          f"Med F1={m_def50['medium_f1']:.4f} | QWK={m_def50['qwk']:.4f} | SevErr={m_def50['severe_err_rate']*100:.2f}%", flush=True)
    print(f"3-Class Argmax     : Acc={m_argmax['accuracy']:.4f} | Macro F1={m_argmax['macro_f1']:.4f} | "
          f"Med F1={m_argmax['medium_f1']:.4f} | QWK={m_argmax['qwk']:.4f} | SevErr={m_argmax['severe_err_rate']*100:.2f}%", flush=True)
    print(f"Calibration (raw)  : NLL={cal['nll']:.4f} | Brier={cal['brier']:.4f} | ECE={cal['ece']:.4f} | MonoViol={raw_viol_pct:.3f}%", flush=True)


if __name__ == "__main__":
    main()
