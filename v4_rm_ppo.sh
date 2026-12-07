#!/usr/bin/env bash
# M4 + M5: reward model on mined preferences, then a PPO pilot on the same
# frozen SFT-best checkpoint.  Generation settings are pinned explicitly, which
# is what the P0 probe showed to be the actual fix for the old KL blow-up.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$PWD/.venv/bin/python
GPU=${GPU:-0}
SFT=runs/sft_v4_s3-merged
RM_DIR=runs/v4/rm/model
PPO_DIR=runs/v4/ppo/model

echo "[$(date +%H:%M:%S)] waiting for mined pairs"
while [[ ! -s runs/v4/rm/rm_mine.pairs.jsonl ]]; do sleep 60; done
while pgrep -f "[v]4_rm_mine.sh" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] pairs ready: $(wc -l < runs/v4/rm/rm_mine.pairs.jsonl) train / $(wc -l < runs/v4/rm/rm_dev.pairs.jsonl) val"

if [[ ! -d "$RM_DIR" ]]; then
  echo "[$(date +%H:%M:%S)] TRAIN RM"
  CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift rlhf --rlhf_type rm --model "$SFT" --train_type full \
    --dataset runs/v4/rm/rm_mine.pairs.jsonl --val_dataset runs/v4/rm/rm_dev.pairs.jsonl \
    --num_train_epochs 1 --max_length 1024 --learning_rate 1e-5 \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 4 --center_rewards_coefficient 0.01 \
    --eval_strategy epoch --save_strategy epoch --save_only_model true \
    --output_dir "$RM_DIR" --add_version false --report_to none > runs/v4_rm_train.log 2>&1 || { echo "RM TRAIN FAILED"; exit 1; }
fi
LAST_RM=$(find "$RM_DIR" -maxdepth 1 -type d -name "checkpoint-*" | sort -t- -k2 -n | tail -1)
[[ -n "$LAST_RM" ]] || { echo "NO RM CHECKPOINT"; exit 1; }
echo "[$(date +%H:%M:%S)] RM=$LAST_RM"

if [[ ! -d "$PPO_DIR/checkpoint-1" ]]; then
  echo "[$(date +%H:%M:%S)] TRAIN PPO"
  CUDA_VISIBLE_DEVICES=$GPU $PWD/.venv/bin/swift rlhf --rlhf_type ppo --model "$SFT" --ref_model "$SFT" \
    --reward_model "$LAST_RM" --train_type full --dataset data/v4/ppo.jsonl \
    --num_train_epochs 1 --num_ppo_epochs 1 --num_mini_batches 1 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
    --local_rollout_forward_batch_size 1 --num_sample_generations 0 \
    --learning_rate 1e-6 --kl_coef 0.05 --max_length 1024 --max_completion_length 512 \
    --temperature 0.9 --top_p 1.0 --top_k 0 --repetition_penalty 1.0 \
    --gradient_checkpointing false --save_steps 4 --save_only_model true \
    --output_dir "$PPO_DIR" --add_version false --report_to none --logging_steps 1 \
    > runs/v4_ppo_train.log 2>&1 || { echo "PPO TRAIN FAILED"; exit 1; }
fi
echo "[$(date +%H:%M:%S)] RM_PPO_DONE"
