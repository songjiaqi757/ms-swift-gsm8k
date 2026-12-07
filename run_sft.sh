#!/usr/bin/env bash
# usage: [TEST=1] [GPU=0] run_sft.sh NAME DATASET VAL LR EPOCHS RANK INSTR(brief|cot)
#
# Checkpoints are chosen on the dev split, never by step number, and the official
# test split is only touched when TEST=1 (locked configurations only).
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NAME=$1; DATA=$2; VAL=$3; LR=$4; EPOCHS=$5; RANK=$6; INSTR=$7
GPU=${GPU:-0}
PY=$PWD/.venv/bin/python
MERGED=runs/$NAME-merged

if [[ "$INSTR" == "cot" ]]; then DEV_IN=${DEV_IN:-data/dev_cot.jsonl}; TEST_IN=${TEST_IN:-data/test_cot.jsonl}; else DEV_IN=${DEV_IN:-data/dev.jsonl}; TEST_IN=${TEST_IN:-data/test.jsonl}; fi

if [[ -s "$MERGED/config.json" ]]; then
  echo "merged exists, skip training"
else
  echo "[$(date +%H:%M:%S)] TRAIN $NAME data=$DATA lr=$LR ep=$EPOCHS rank=$RANK instr=$INSTR"
  CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift sft \
    --model assets/Qwen2.5-1.5B-Instruct --train_type lora --dataset "$DATA" --val_dataset "$VAL" \
    --lora_rank "$RANK" --lora_alpha $((RANK*2)) --target_modules all-linear \
    --num_train_epochs "$EPOCHS" --max_length 1536 --learning_rate "$LR" \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
    --eval_strategy epoch --save_strategy steps --save_steps 100 --save_total_limit 5 \
    --use_hf true --torch_dtype bfloat16 --attn_impl sdpa --seed "${SEED:-42}" \
    --logging_steps 5 --report_to none --split_dataset_ratio 0 \
    --output_dir "runs/$NAME" --create_checkpoint_symlink false --add_version false 2>&1 \
    || { echo "TRAIN FAILED"; exit 1; }

  # pick the checkpoint by dev accuracy, not by step number
  best=""; best_acc="-1"
  for ck in $(find "runs/$NAME" -maxdepth 2 -type d -name "checkpoint-*" | sort -t- -k2 -n); do
    tag=$(basename "$ck")
    out="runs/$NAME.dev.$tag.jsonl"
    echo "[$(date +%H:%M:%S)] SELECT eval $tag"
    CUDA_VISIBLE_DEVICES=$GPU $PY generate.py eval --model assets/Qwen2.5-1.5B-Instruct --adapter "$ck" \
      --input "$DEV_IN" --output "$out" --batch 32 --tokens 512 --seed 42 > /dev/null 2>&1 || continue
    acc=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['numeric_accuracy'])" "${out%.jsonl}.metrics.json")
    echo "  $tag dev_accuracy=$acc"
    if $PY -c "import sys;sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)" "$acc" "$best_acc"; then
      best_acc=$acc; best=$ck
    fi
  done
  if [[ -z "$best" ]]; then
    best=$(find "runs/$NAME" -maxdepth 2 -type d -name "checkpoint-*" | sed 's/.*-//' | sort -n | tail -1)
    best=$(find "runs/$NAME" -maxdepth 2 -type d -name "checkpoint-$best" | head -1)
    echo "WARN: dev selection failed, falling back to $best"
  fi
  echo "[$(date +%H:%M:%S)] EXPORT $NAME from $(basename "$best") (dev=$best_acc)"
  CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift export --adapters "$best" \
    --use_hf true --merge_lora true --output_dir "$MERGED" 2>&1 | tail -2
  [[ -s "$MERGED/config.json" ]] || { echo "EXPORT FAILED"; exit 1; }
fi

echo "[$(date +%H:%M:%S)] EVAL $NAME dev"
CUDA_VISIBLE_DEVICES=$GPU $PY generate.py eval --model "$MERGED" --input "$DEV_IN" \
  --output "runs/$NAME.dev.jsonl" --batch 32 --tokens 512 --seed 42
if [[ "${TEST:-0}" == "1" ]]; then
  echo "[$(date +%H:%M:%S)] EVAL $NAME test"
  CUDA_VISIBLE_DEVICES=$GPU $PY generate.py eval --model "$MERGED" --input "$TEST_IN" \
    --output "runs/$NAME.test.jsonl" --batch 32 --tokens 512 --seed 42
fi
echo "[$(date +%H:%M:%S)] DONE $NAME"
