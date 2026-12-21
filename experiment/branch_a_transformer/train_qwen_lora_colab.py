"""Colab/Kaggle GPU trainer for Branch A — LoRA Code/Math LLM (Qwen2.5-Coder-1.5B or Qwen3-0.6B).

Exports standardized raw logits + fold IDs into:
    <output-dir>/<model_id>_<tag>_oof.npz

Features:
- 100% identical train/test prompt formatting computed strictly from ``title_clean_v2`` &
  ``description_clean_v2`` (zero train/test schema mismatch).
- Optional 4-bit QLoRA (``--use-4bit``) for 16 GB T4; full bf16 LoRA on L4/A100.
- Per-fold resume safety: completed folds save ``val_logits.npy``, ``test_logits.npy`` (if
  unlabeled ``--test-texts-csv`` is passed), and ``fold_info.json``.
- STRICT GUARDRAIL: ``--test-texts-csv`` asserts ZERO label columns exist; test labels are
  never loaded or evaluated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from scipy.special import expit, softmax
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

_POW10_EXP_RE = re.compile(r"10\s*\^\s*\{?\s*(\d{1,2})\s*\}?|(?<![a-zA-Z0-9])1[eE]\+?(\d{1,2})\b")
_POW10_LIT_RE = re.compile(r"(?<!\d)1((?:,000| 000)+|0{2,})(?!\d)")
_MOD_1E9_7_RE = re.compile(r"10\s*\^\s*9\s*\+\s*7|1[,\s]?000[,\s]?000[,\s]?007")
_MOD_998_RE = re.compile(r"998[,\s]?244[,\s]?353")
_MOD_WORD_RE = re.compile(r"\b(?:modulo|mod)\b", flags=re.IGNORECASE)
_FORBIDDEN_LABEL_COLS = ("y_3class", "problem_class", "problem_score", "label", "target")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_precision() -> tuple[torch.device, torch.dtype | None, bool]:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.device("cuda"), torch.bfloat16, False
        return torch.device("cuda"), torch.float16, True
    return torch.device("cpu"), None, False


def _extract_max_pow10_text(text: str) -> int:
    masked = _MOD_1E9_7_RE.sub(" ", _MOD_998_RE.sub(" ", text))
    best = 0
    for m in _POW10_EXP_RE.finditer(masked):
        k = int(m.group(1) or m.group(2))
        if k <= 18 and k > best:
            best = k
    for m in _POW10_LIT_RE.finditer(masked):
        zeros = m.group(1).count("0")
        if zeros <= 18 and zeros > best:
            best = zeros
    return best


def build_llm_prompts(df: pd.DataFrame) -> list[str]:
    """Deterministic text-only LLM prompt (100% identical on train & unlabeled test)."""
    prompts = []
    titles = df["title_clean_v2"].fillna("").astype(str).tolist()
    descs = df["description_clean_v2"].fillna("").astype(str).tolist()
    for title, desc in zip(titles, descs):
        m1 = bool(_MOD_1E9_7_RE.search(desc))
        m2 = bool(_MOD_998_RE.search(desc))
        mwc = bool(_MOD_WORD_RE.search(desc))
        mod_str = (
            "1e9+7, 998244353" if (m1 and m2)
            else "1e9+7" if m1
            else "998244353" if m2
            else "Yes" if mwc
            else "No"
        )
        max_p10 = _extract_max_pow10_text(desc)
        bound_str = f"10^{max_p10}" if max_p10 > 0 else "Unknown"
        prompts.append(
            "Task: Rate the competitive programming algorithmic difficulty (Easy / Medium / Hard) "
            "from the required algorithms, time-complexity constraints, and math.\n"
            f"Title: {title}\nConstraints: MaxBound={bound_str}, Modulo={mod_str}\n"
            f"Statement:\n{desc}"
        )
    return prompts


class LLMTokenDataset(Dataset):
    def __init__(self, input_ids: list[list[int]], y: np.ndarray):
        self.input_ids = input_ids
        self.y = y.astype(np.int64)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        y = int(self.y[idx])
        return {
            "input_ids": self.input_ids[idx],
            "y": y,
            "ord_targets": [1.0 if y >= 1 else 0.0, 1.0 if y >= 2 else 0.0],
        }


class RightPadCollator:
    def __init__(self, pad_id: int, max_length: int):
        self.pad_id = int(pad_id)
        self.max_length = int(max_length)

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(b["input_ids"]) for b in batch)
        if max_l % 8 != 0:
            max_l = min(self.max_length, max_l + (8 - max_l % 8))
        bs = len(batch)
        input_ids = torch.full((bs, max_l), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
        y = torch.empty(bs, dtype=torch.long)
        ord_t = torch.empty((bs, 2), dtype=torch.float32)
        for i, b in enumerate(batch):
            seq = b["input_ids"][:max_l]
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, : len(seq)] = 1
            y[i] = b["y"]
            ord_t[i] = torch.tensor(b["ord_targets"], dtype=torch.float32)
        return {"input_ids": input_ids, "attention_mask": attn_mask, "y": y, "ord_targets": ord_t}


def logits_to_outputs(logits: np.ndarray, head_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if head_type == "ordinal_2logit":
        p1 = expit(logits[:, 0])
        p2 = np.minimum(p1, expit(logits[:, 1]))
        p_ge = np.column_stack([p1, p2]).astype(np.float32)
        p3 = np.clip(np.column_stack([1.0 - p1, p1 - p2, p2]), 1e-7, 1.0)
        p3 = (p3 / p3.sum(axis=1, keepdims=True)).astype(np.float32)
        preds = np.where(p2 >= 0.5, 2, np.where(p1 >= 0.5, 1, 0))
    else:
        p3 = softmax(logits, axis=1).astype(np.float32)
        p1 = np.clip(p3[:, 1] + p3[:, 2], 0.0, 1.0)
        p2 = np.minimum(p1, np.clip(p3[:, 2], 0.0, 1.0))
        p_ge = np.column_stack([p1, p2]).astype(np.float32)
        preds = p3.argmax(axis=1)
    return p_ge, p3, preds


def compute_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor], head_type: str, aux_mse_weight: float) -> torch.Tensor:
    if head_type == "ordinal_2logit":
        bce = nn.functional.binary_cross_entropy_with_logits(logits, batch["ord_targets"])
        if aux_mse_weight > 0.0:
            probs = torch.sigmoid(logits)
            mse = nn.functional.mse_loss(probs[:, 0] + probs[:, 1], batch["y"].float())
            return bce + aux_mse_weight * mse
        return bce
    ce = nn.functional.cross_entropy(logits, batch["y"], label_smoothing=0.03)
    if aux_mse_weight > 0.0:
        probs = torch.softmax(logits, dim=-1)
        mse = nn.functional.mse_loss(probs[:, 1] + 2.0 * probs[:, 2], batch["y"].float())
        return ce + aux_mse_weight * mse
    return ce


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    input_ids: list[list[int]],
    y_dummy: np.ndarray,
    collator: RightPadCollator,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> np.ndarray:
    model.eval()
    lengths = np.array([len(s) for s in input_ids], dtype=np.int32)
    order = np.argsort(lengths)
    ds = LLMTokenDataset([input_ids[i] for i in order], y_dummy[order])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=2)
    chunks = []
    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=inp, attention_mask=mask).logits
        chunks.append(logits.float().cpu().numpy())
    ordered_logits = np.concatenate(chunks, axis=0)
    restored = np.empty_like(ordered_logits)
    restored[order] = ordered_logits
    return restored.astype(np.float32)


def train_or_resume_fold(
    fold: int,
    encoded_ids: list[list[int]],
    y: np.ndarray,
    folds: np.ndarray,
    test_encoded_ids: list[list[int]] | None,
    args: argparse.Namespace,
    tokenizer: AutoTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_grad_scaler: bool,
    ckpt_dir: Path,
) -> tuple[np.ndarray, np.ndarray | None, float, dict]:
    fold_dir = ckpt_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    val_npy = fold_dir / "val_logits.npy"
    test_npy = fold_dir / "test_logits.npy"
    info_json = fold_dir / "fold_info.json"

    if val_npy.exists() and info_json.exists() and (test_encoded_ids is None or test_npy.exists()):
        print(f"[Fold {fold}] Resuming cached fold predictions from {fold_dir}", flush=True)
        info = json.loads(info_json.read_text(encoding="utf-8"))
        va_logits = np.load(val_npy).astype(np.float32)
        te_logits = np.load(test_npy).astype(np.float32) if test_encoded_ids is not None else None
        return va_logits, te_logits, float(info["train_macro_f1"]), info

    seed_everything(args.seed + fold)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    collator = RightPadCollator(tokenizer.pad_token_id, args.max_length)
    tr_loader = DataLoader(
        LLMTokenDataset([encoded_ids[i] for i in tr_idx], y[tr_idx]),
        batch_size=args.micro_bs,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    num_labels = 2 if args.head_type == "ordinal_2logit" else 3
    bnb_cfg = None
    if args.use_4bit and device.type == "cuda":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype or torch.float16,
        )

    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        quantization_config=bnb_cfg,
        torch_dtype=amp_dtype if bnb_cfg is None else None,
        device_map="auto" if bnb_cfg is not None else None,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.use_cache = False

    if bnb_cfg is not None:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        if args.grad_checkpointing:
            base_model.gradient_checkpointing_enable()
        base_model.to(device)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        modules_to_save=["score"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.10 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_grad_scaler and bnb_cfg is None))

    best_f1, best_qwk, best_epoch = -1.0, -1.0, 0.0
    best_logits = None
    best_adapter_state = None
    patience_ctr = 0
    eval_every = max(1, steps_per_epoch // 2)
    va_ids = [encoded_ids[i] for i in va_idx]
    y_va = y[va_idx]
    t_start = time.perf_counter()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step_in_ep, batch in enumerate(tr_loader, start=1):
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(input_ids=batch_dev["input_ids"], attention_mask=batch_dev["attention_mask"]).logits
                loss = compute_loss(out, batch_dev, args.head_type, args.aux_mse_weight) / args.grad_accum
            scaler.scale(loss).backward()

            if step_in_ep % args.grad_accum == 0 or step_in_ep == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % eval_every == 0 or step_in_ep == len(tr_loader):
                    va_logits = predict_logits(model, va_ids, y_va, collator, args.eval_bs, device, amp_dtype)
                    _, _, preds = logits_to_outputs(va_logits, args.head_type)
                    f1 = float(f1_score(y_va, preds, average="macro"))
                    qwk = float(cohen_kappa_score(y_va, preds, weights="quadratic"))
                    acc = float(accuracy_score(y_va, preds))
                    ep_frac = epoch - 1 + step_in_ep / len(tr_loader)
                    print(f"[Fold {fold} | Ep {ep_frac:.2f}] Val Acc={acc:.4f} | Macro F1={f1:.4f} | QWK={qwk:.4f}", flush=True)
                    improved = (f1 > best_f1 + 1e-4) or (abs(f1 - best_f1) <= 1e-4 and qwk > best_qwk)
                    if improved:
                        best_f1, best_qwk, best_epoch = f1, qwk, ep_frac
                        best_logits = va_logits.copy()
                        patience_ctr = 0
                        model.save_pretrained(fold_dir / "best_adapter")
                        best_adapter_state = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ("lora_" in k or "score" in k)
                        }
                    else:
                        patience_ctr += 1
                    model.train()

        if patience_ctr >= args.patience * 2:
            print(f"[Fold {fold}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    # Restore best LoRA + score weights before honest train eval & optional unlabeled test forward pass
    if best_adapter_state is not None:
        model.load_state_dict(best_adapter_state, strict=False)

    tr_logits = predict_logits(model, [encoded_ids[i] for i in tr_idx], y[tr_idx], collator, args.eval_bs, device, amp_dtype)
    _, _, tr_preds = logits_to_outputs(tr_logits, args.head_type)
    train_f1 = float(f1_score(y[tr_idx], tr_preds, average="macro"))

    te_logits = None
    if test_encoded_ids is not None:
        te_dummy = np.zeros(len(test_encoded_ids), dtype=np.int64)
        te_logits = predict_logits(model, test_encoded_ids, te_dummy, collator, args.eval_bs, device, amp_dtype)
        np.save(test_npy, te_logits)

    np.save(val_npy, best_logits)
    info = {
        "fold": fold,
        "best_epoch": round(best_epoch, 2),
        "best_val_macro_f1": round(best_f1, 5),
        "best_val_qwk": round(best_qwk, 5),
        "train_macro_f1": round(train_f1, 5),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }
    info_json.write_text(json.dumps(info, indent=2), encoding="utf-8")

    del model, base_model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_logits, te_logits, train_f1, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--test-texts-csv", type=Path, default=None, help="Optional UNLABELED v2_test_texts_for_colab.csv.gz")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-Coder-1.5B", help="Or Qwen/Qwen3-0.6B")
    ap.add_argument("--model-id", type=str, default="branch_a_qwen25_coder_15b_lora")
    ap.add_argument("--head-type", type=str, choices=["ordinal_2logit", "softmax_3logit"], default="ordinal_2logit")
    ap.add_argument("--aux-mse-weight", type=float, default=0.15)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--use-4bit", action="store_true", help="Enable QLoRA NF4 for 16 GB T4 GPUs")
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device, amp_dtype, use_scaler = detect_precision()
    print(f"Device={device} | AMP={amp_dtype} | 4bit={args.use_4bit} | Model={args.model_name}", flush=True)

    df = pd.read_csv(args.data_dir / "v2_train_domain_features.csv", keep_default_na=False)
    folds = np.load(args.data_dir / "v2_cv_folds.npy").astype(np.int32)
    y = df["y_3class"].to_numpy(dtype=np.int32)
    n_total = len(y)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    head_len = int(args.max_length * 0.75)
    tail_len = args.max_length - head_len

    def encode_prompts(prompts_list: list[str]) -> list[list[int]]:
        enc = tokenizer(prompts_list, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
        return [ids if len(ids) <= args.max_length else (ids[:head_len] + ids[-tail_len:]) for ids in enc]

    encoded_ids = encode_prompts(build_llm_prompts(df))

    test_encoded_ids = None
    if args.test_texts_csv is not None:
        df_test = pd.read_csv(args.test_texts_csv, keep_default_na=False)
        for bad in _FORBIDDEN_LABEL_COLS:
            assert bad not in df_test.columns, f"GUARDRAIL VIOLATION: label column {bad!r} found in test texts CSV!"
        test_encoded_ids = encode_prompts(build_llm_prompts(df_test))
        print(f"Loaded {len(test_encoded_ids)} UNLABELED test texts (zero label columns verified).", flush=True)

    num_logits = 2 if args.head_type == "ordinal_2logit" else 3
    oof_logits = np.full((n_total, num_logits), np.nan, dtype=np.float32)
    oof_probs3 = np.full((n_total, 3), np.nan, dtype=np.float32)
    oof_pge = np.full((n_total, 2), np.nan, dtype=np.float32)
    eval_mask = np.zeros(n_total, dtype=bool)
    train_f1s, fold_infos, test_logits_folds = [], [], []

    ckpt_dir = args.output_dir / f"ckpts_{args.model_id}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for k in args.folds:
        va_idx = np.where(folds == k)[0]
        va_logits, te_logits, tr_f1, info = train_or_resume_fold(
            k, encoded_ids, y, folds, test_encoded_ids, args, tokenizer, device, amp_dtype, use_scaler, ckpt_dir
        )
        p_ge, p3, _ = logits_to_outputs(va_logits, args.head_type)
        oof_logits[va_idx] = va_logits
        oof_probs3[va_idx] = p3
        oof_pge[va_idx] = p_ge
        eval_mask[va_idx] = True
        train_f1s.append(tr_f1)
        fold_infos.append(info)
        if te_logits is not None:
            test_logits_folds.append(te_logits)

    tag = "full5fold" if len(args.folds) == 5 else "fold" + "_".join(str(k) for k in args.folds)
    out_npz = args.output_dir / f"{args.model_id}_{tag}_oof.npz"
    meta = {
        "model_id": f"{args.model_id}_{tag}",
        "model_name": args.model_name,
        "head_type": args.head_type,
        "aux_mse_weight": args.aux_mse_weight,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "use_4bit": args.use_4bit,
        "max_length": args.max_length,
        "folds_run": args.folds,
        "has_unlabeled_test_logits": bool(len(test_logits_folds) > 0),
        "fold_infos": fold_infos,
    }
    payload = dict(
        model_id=np.array(f"{args.model_id}_{tag}"),
        branch=np.array("branch_a"),
        head_type=np.array(args.head_type),
        oof_logits=oof_logits,
        oof_probs_3class=oof_probs3,
        oof_p_ge=oof_pge,
        fold_ids=folds,
        eval_mask=eval_mask,
        y_true=y,
        train_macro_f1=np.array(float(np.mean(train_f1s)), dtype=np.float64),
        metadata_json=np.array(json.dumps(meta, indent=2)),
    )
    if test_logits_folds:
        payload["test_logits"] = np.mean(test_logits_folds, axis=0).astype(np.float32)
        payload["test_logits_per_fold"] = np.stack(test_logits_folds, axis=0).astype(np.float32)

    np.savez_compressed(out_npz, **payload)
    (args.output_dir / f"{args.model_id}_{tag}_summary.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved standardized Branch A artifact: {out_npz}", flush=True)


if __name__ == "__main__":
    main()
