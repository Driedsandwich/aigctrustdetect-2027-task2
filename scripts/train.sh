#!/usr/bin/env bash
# Train the submitted model into runs/final (seed 42, fold 0 held out).
# Needs two CUDA GPUs with 15 GB each; about 85 minutes on 2 x Tesla T4, plus 10 minutes of validation.
#
# scripts/train.sh LANGUAGE, for example "Arabic", repeats a language-removal run instead.
set -euo pipefail
language=${1:-}
out=runs/final
extra=()
if [[ -n $language ]]; then
  out="runs/without_${language// /_}"
  extra=(--holdout_lang "$language" --no-save_weights)
fi
python -m detector.train_encoder \
  --train data/2_train.json --out "$out" --seed 42 --fold 0 --balanced \
  --model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 \
  --lora 16 --lr 2e-4 --warmup 0.06 --decay --augment 0.5 \
  --max_len 512 --epochs 3 --bs 16 --grad_accum 2 --eval_bs 32 \
  --device cuda --gpus 2 --fp16 --gradient_checkpointing ${extra[@]+"${extra[@]}"}
