# Branch A — Fine-Tuned Transformer & LoRA Code/Math LLM (Colab / Kaggle GPU)

## Quickest Way: Plug-and-Play Notebook
Open `colab_branch_a_bakeoff_and_5fold.ipynb` in Google Colab or Kaggle.

## Files to Upload to Colab / Kaggle (`MyDrive/taco_branch_a/`)
1. `v2_train_domain_features.csv` *(from `task-prediction/artifacts/`)*
2. `v2_cv_folds.npy` *(from `task-prediction/artifacts/`)*
3. `v2_test_texts_for_colab.csv.gz` *(optional — strictly **unlabeled** texts with zero label columns; lets each GPU fold cache `test_logits` inside the `.npz` so you never have to re-run Colab later)*
4. `train_modernbert_colab.py` and `train_qwen_lora_colab.py`

> Both scripts support **per-fold resume safety** (if Colab disconnects mid-run, re-running skips already completed folds) and guarantee 100% identical train/test prompt formatting from `title_clean_v2` and `description_clean_v2`.

## Step 1 — Fold-0 Bake-Off Gate (Compare Before Running All 5 Folds)

### Contender 1: `ModernBERT-base` (Ordinal 2-Logit + 0.15 Expected-Score MSE)
```bash
python train_modernbert_colab.py \
  --data-dir /content/data \
  --output-dir /content/outputs \
  --model-name answerdotai/ModernBERT-base \
  --model-id branch_a_modernbert_base \
  --head-type ordinal_2logit \
  --aux-mse-weight 0.15 \
  --folds 0 \
  --max-length 1024 \
  --epochs 4 --patience 1 --micro-bs 8 --grad-accum 4 --lr 2.5e-5 --grad-checkpointing
```

### Contender 2: LoRA `Qwen2.5-Coder-1.5B` (Add `--use-4bit` on 16 GB T4; omit on L4/A100)
```bash
pip install -q peft bitsandbytes accelerate
python train_qwen_lora_colab.py \
  --data-dir /content/data \
  --output-dir /content/outputs \
  --model-name Qwen/Qwen2.5-Coder-1.5B \
  --model-id branch_a_qwen25_coder_15b_lora \
  --head-type ordinal_2logit \
  --aux-mse-weight 0.15 \
  --folds 0 \
  --max-length 1024 \
  --epochs 3 --patience 1 --micro-bs 4 --grad-accum 8 --lr 1.5e-4 --lora-r 16 --use-4bit
```
*(Alternatively swap `--model-name Qwen/Qwen3-0.6B --model-id branch_a_qwen3_06b_lora` for faster runs without 4-bit quantization.)*

## Step 2 — Full 5-Fold CV for the Winning Backbone
Once Fold 0 beats the locked Branch B/C Fold-0 benchmark cleanly, re-run the winner with `--folds 0 1 2 3 4` and copy the resulting `*_full5fold_oof.npz` into:
`task-prediction/experiment/branch_a_transformer/outputs/`

Then re-run `python experiment/meta_ensemble/run_meta_ensemble.py` locally—it automatically detects any full 5-fold Branch A `.npz` in `branch_a_transformer/outputs/` and includes it in nested-CV calibration, blending, and prior-shift testing.
