#!/usr/bin/env bash
# usage: passk_shard.sh GPU PART_IN PART_OUT
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=$1; IN=$2; OUT=$3
CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/python generate.py mine \
  --model assets/Qwen2.5-1.5B-Instruct --input "$IN" --output "$OUT" \
  --batch 6 --samples 16 --tokens 512 --seed 42 > "${OUT%.jsonl}.log" 2>&1
echo "shard $IN exit=$?"
