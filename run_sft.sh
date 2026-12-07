#!/usr/bin/env bash
# usage: run_sft.sh NAME DATASET VAL LOSS LR EPOCHS RANK INSTR(brief|cot)
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NAME=$1; DATA=$2; VAL=$3; LR=$4; EPOCHS=$5; RANK=$6; INSTR=$7
PY=$PWD/.venv/bin/python
MERGED=runs/$NAME-merged
if [[ -s "$MERGED/config.json" ]]; then echo "merged exists, skip training"; else
  echo "[$(date +%H:%M:%S)] TRAIN $NAME data=$DATA lr=$LR ep=$EPOCHS rank=$RANK"
  CUDA_VISIBLE_DEVICES=0 $PWD/.venv/bin/swift sft \
    --model assets/Qwen2.5-1.5B-Instruct --train_type lora --dataset "$DATA" --val_dataset "$VAL" \
    --lora_rank "$RANK" --lora_alpha $((RANK*2)) --target_modules all-linear \
    --num_train_epochs "$EPOCHS" --max_length 768 --learning_rate "$LR" \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
    --eval_strategy epoch --save_strategy epoch --save_total_limit 2 \
    --use_hf true --torch_dtype bfloat16 --attn_impl sdpa --seed 42 \
    --logging_steps 5 --report_to none --split_dataset_ratio 0 \
    --output_dir "runs/$NAME" --create_checkpoint_symlink false --add_version false 2>&1 || { echo "TRAIN FAILED"; exit 1; }
  ckdir=$(find runs/$NAME -maxdepth 2 -type d -name "checkpoint-*" | sed 's/.*-//' | sort -n | tail -1)
  ck=$(find runs/$NAME -maxdepth 2 -type d -name "checkpoint-$ckdir" | head -1)
  echo "[$(date +%H:%M:%S)] EXPORT $NAME from checkpoint-$ck"
  CUDA_VISIBLE_DEVICES=0 $PWD/.venv/bin/swift export --adapters "$ck" \
    --use_hf true --merge_lora true --output_dir "$MERGED" 2>&1 | tail -3
  [[ -s "$MERGED/config.json" ]] || { echo "EXPORT FAILED"; exit 1; }
fi
EVAL_IN=data/test.jsonl; EVAL_DEV=data/dev.jsonl
if [[ "$INSTR" == "cot" ]]; then EVAL_IN=data/test_cot.jsonl; EVAL_DEV=data/dev_cot.jsonl; fi
echo "[$(date +%H:%M:%S)] EVAL $NAME dev"
CUDA_VISIBLE_DEVICES=0 $PY generate.py eval --model "$MERGED" --input "$EVAL_DEV" \
  --output "runs/$NAME.dev.jsonl" --batch 32 --tokens 512 --seed 42
echo "[$(date +%H:%M:%S)] EVAL $NAME test"
CUDA_VISIBLE_DEVICES=0 $PY generate.py eval --model "$MERGED" --input "$EVAL_IN" \
  --output "runs/$NAME.test.jsonl" --batch 32 --tokens 512 --seed 42
echo "[$(date +%H:%M:%S)] DONE $NAME"
