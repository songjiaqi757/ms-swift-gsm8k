#!/usr/bin/env bash
# Waits for the K=8 rollout generation, then builds S2 (self-RFT) and S3
# (self-RFT + GSM8K reference for questions without a correct sample) and
# trains both in parallel, one per GPU.  S1 (reference-only) is run separately.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$PWD/.venv/bin/python
P0=runs/v4/rft/sft.k8.p0.pairs.rollouts.jsonl
P1=runs/v4/rft/sft.k8.p1.pairs.rollouts.jsonl

echo "[$(date +%H:%M:%S)] waiting for rollouts"
while :; do
  if [[ -s $P0 && -s $P1 ]]; then
    if ! pgrep -f "[g]enerate.py mine" > /dev/null; then break; fi
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] rollouts ready"

mkdir -p data/v4/rft
$PY rft_build.py $P0 $P1 --out data/v4/rft/s2.jsonl --max-per-q 1
$PY rft_build.py $P0 $P1 --out data/v4/rft/s3.jsonl --max-per-q 1 --fallback data/v4/sft.jsonl
$PY mkprompt.py data/v4/rft/s3.jsonl data/v4/rft/s3.prompt.jsonl 2>/dev/null || true

echo "[$(date +%H:%M:%S)] train S2 on GPU0 / S3 on GPU1"
DEV_IN=data/v4/dev.jsonl GPU=0 nohup setsid bash run_sft.sh sft_v4_s2 data/v4/rft/s2.jsonl data/v4/sft_val.jsonl 2e-5 1 16 cot > runs/sft_v4_s2.log 2>&1 < /dev/null &
sleep 5
DEV_IN=data/v4/dev.jsonl GPU=1 nohup setsid bash run_sft.sh sft_v4_s3 data/v4/rft/s3.jsonl data/v4/sft_val.jsonl 2e-5 1 16 cot > runs/sft_v4_s3.log 2>&1 < /dev/null &
wait
echo "[$(date +%H:%M:%S)] S2S3_DONE"
