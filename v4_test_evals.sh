#!/usr/bin/env bash
# Sequential official-test evaluation of the pre-registered core checkpoints.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${GPU:-1}
PY=$PWD/.venv/bin/python
for name in "$@"; do
  out="runs/${name}.test.jsonl"
  [[ -s "${out%.jsonl}.metrics.json" ]] && { echo "skip $name (done)"; continue; }
  echo "[$(date +%H:%M:%S)] TEST $name"
  CUDA_VISIBLE_DEVICES=$GPU $PY generate.py eval --model "runs/${name}-merged" \
    --input data/v4/test.jsonl --output "$out" --batch 32 --tokens 512 --seed 42 2>&1 | tail -9
done
echo "[$(date +%H:%M:%S)] TEST_EVALS_DONE"
