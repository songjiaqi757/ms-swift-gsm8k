#!/usr/bin/env bash
# usage: grpo_v4.sh NAME MODEL STEPS GPU [G] [LR] [BETA] [MAXCOMP] [DYNAMIC]
# GRPO from a frozen SFT-best checkpoint with an explicit generation config.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NAME=$1; MODEL=$2; STEPS=$3; GPU=${4:-0}; G=${5:-8}; LR=${6:-2e-6}; BETA=${7:-0.01}
MAXCOMP=${8:-512}; DYN=${9:-false}
export V8_COUNTS="$PWD/runs/$NAME.scored.jsonl" V8_GROUP="$G"
rm -rf "runs/$NAME" "runs/$NAME-merged"
CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift rlhf --rlhf_type grpo \
  --model "$MODEL" --train_type lora --use_hf true --torch_dtype bfloat16 --attn_impl sdpa \
  --gradient_checkpointing false --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
  --dataset data/v4/rollout.jsonl --split_dataset_ratio 0 --external_plugins "$PWD/count_reward8.py" \
  --reward_funcs gsm_counted_numeric --loss_type grpo --beta "$BETA" --temperature 0.9 \
  --top_p 0.95 --top_k 0 --repetition_penalty 1.0 \
  --num_generations "$G" --generation_batch_size 16 --dynamic_sample "$DYN" \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 2 \
  --max_length 1024 --max_completion_length "$MAXCOMP" --max_steps "$STEPS" --learning_rate "$LR" \
  --seed 42 --data_seed 42 --logging_steps 1 --report_to none --use_vllm false --log_completions true \
  --output_dir "runs/$NAME" --create_checkpoint_symlink false --save_steps 50 --save_only_model true \
  --add_version false > "runs/$NAME.log" 2>&1
echo "GRPO_EXIT=$?"
ck=$(find "runs/$NAME" -maxdepth 2 -type d -name "checkpoint-*" | sed 's/.*-//' | sort -n | tail -1)
ck=$(find "runs/$NAME" -maxdepth 2 -type d -name "checkpoint-$ck" | head -1)
[[ -n "$ck" ]] || { echo "NO CHECKPOINT"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift export --adapters "$ck" --use_hf true --merge_lora true \
  --output_dir "runs/$NAME-merged" >/dev/null 2>&1
DEV_IN=data/v4/dev.jsonl CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/python generate.py eval --model "runs/$NAME-merged" \
  --input data/v4/dev.jsonl --output "runs/$NAME.dev.jsonl" --batch 32 --tokens 512 --seed 42
echo "GRPO_DONE=$NAME"
