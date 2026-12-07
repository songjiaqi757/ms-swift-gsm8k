#!/usr/bin/env bash
# Test-split evaluation for the GRPO arms once both runs have a merged model.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while pgrep -f "[g]rpo_v4.sh" > /dev/null; do sleep 60; done
for name in grpo_v4_g8 grpo_v4_dyn; do
  [[ -d "runs/$name-merged" ]] || { echo "missing $name-merged"; continue; }
  DEV_IN=data/v4/dev.jsonl CUDA_VISIBLE_DEVICES=1 $PWD/.venv/bin/python generate.py eval --model "runs/$name-merged" \
    --input data/v4/test.jsonl --output "runs/$name.test.jsonl" --batch 32 --tokens 512 --seed 42 2>&1 | tail -9
done
echo "[$(date +%H:%M:%S)] GRPO_TESTS_DONE"
