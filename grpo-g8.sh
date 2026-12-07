#!/usr/bin/env bash
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export V8_COUNTS="$PWD/runs/grpo-g8.scored.jsonl" V8_GROUP=8
rm -rf runs/grpo-g8
CUDA_VISIBLE_DEVICES=0 $PWD/.venv/bin/swift rlhf --rlhf_type grpo \
  --model runs/sft-merged --train_type lora --use_hf true --torch_dtype bfloat16 --attn_impl sdpa \
  --gradient_checkpointing false --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
  --dataset data/rollout.jsonl --split_dataset_ratio 0 --external_plugins "$PWD/count_reward8.py" \
  --reward_funcs gsm_counted_numeric --loss_type grpo --beta 0.04 --temperature 0.9 \
  --num_generations 8 --generation_batch_size 16 --dynamic_sample false \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 2 \
  --max_length 512 --max_completion_length 256 --max_steps 80 --learning_rate 5e-6 \
  --seed 42 --data_seed 42 --logging_steps 1 --report_to none --use_vllm false --log_completions true \
  --output_dir runs/grpo-g8 --create_checkpoint_symlink false --save_steps 80 --save_only_model true \
  --add_version false > runs/grpo-g8.log 2>&1
echo "GRPO_G8_EXIT=$?"
ck=$(find runs/grpo-g8 -maxdepth 2 -type d -name "checkpoint-80" | head -1)
CUDA_VISIBLE_DEVICES=0 $PWD/.venv/bin/swift export --adapters "$ck" --use_hf true --merge_lora true \
  --output_dir runs/grpo-g8-merged >/dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 $PWD/.venv/bin/python generate.py eval --model runs/grpo-g8-merged \
  --input data/dev.jsonl --output runs/grpo-g8.dev.jsonl --batch 32 --tokens 512 --seed 42
