#!/usr/bin/env bash
# Preference mining for the reward model, from the frozen SFT-best checkpoint.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$PWD/.venv/bin/python
mkdir -p runs/v4/rm
for split in rm_mine rm_dev; do
  out="runs/v4/rm/${split}.pairs.jsonl"
  [[ -s "$out" ]] && { echo "skip $split"; continue; }
  echo "[$(date +%H:%M:%S)] MINE $split"
  CUDA_VISIBLE_DEVICES=0 $PY generate.py mine --model runs/sft_v4_s3-merged \
    --input "data/v4/${split}.jsonl" --output "$out" --batch 8 --samples 8 --tokens 512 --seed 42 2>&1 | tail -2
done
echo "[$(date +%H:%M:%S)] RM_MINE_DONE"
