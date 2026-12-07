#!/usr/bin/env bash
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
PY=$PWD/.venv/bin/python
mkdir -p runs/len
run_one () {
  local run="$1" model="$2" adapter="$3" tokens="$4"
  local out="runs/len/${run}.test.len${tokens}.jsonl"
  if [[ -s "$out" ]]; then echo "skip $out"; return; fi
  echo "[$(date +%H:%M:%S)] START $run tokens=$tokens"
  CUDA_VISIBLE_DEVICES=0 $PY generate.py eval --model "$model" ${adapter:+--adapter "$adapter"} \
    --input data/test.jsonl --output "$out" --batch 16 --tokens "$tokens" --seed 42
  echo "[$(date +%H:%M:%S)] DONE $run tokens=$tokens rc=$?"
}
for T in 512 1024; do
  run_one base assets/Qwen2.5-1.5B-Instruct "" "$T"
  run_one sft  runs/sft-merged "" "$T"
done
echo ALL_DONE
