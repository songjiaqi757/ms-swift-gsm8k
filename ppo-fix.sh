#!/usr/bin/env bash
# Verify the two PPO generation bugs and their fix on the real 1.5B model.
set -uo pipefail
cd /ai/sjq/ms-swift-gsm8k
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$PWD/.venv/bin/python
TRL=$PWD/.venv/lib/python3.11/site-packages/trl/trainer/ppo_trainer.py
cp -n "$TRL" "$TRL.orig"
$PY - "$TRL" << 'PYEOF'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = """                    logits = logitss[i : i + args.local_rollout_forward_batch_size]
                    logprob = selective_log_softmax(logits, response)"""
new = """                    logits = logitss[i : i + args.local_rollout_forward_batch_size]
                    # PATCH: rollout log-probs must use the same temperature as
                    # ref/new log-probs (lines ~500 and ~609), else ratio != 1 at step 0.
                    logits = logits / (args.temperature + 1e-7)
                    logprob = selective_log_softmax(logits, response)"""
if new in s:
    print("already patched")
else:
    assert old in s, "pattern not found"
    p.write_text(s.replace(old, new)); print("patched trl ppo_trainer.py")
PYEOF
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 \
  $PWD/.venv/bin/swift rlhf --rlhf_type ppo \
  --model runs/sft-merged --ref_model runs/sft-merged --reward_model "$PWD/runs/rm/last" \
  --train_type full --dataset data/ppo-smoke.jsonl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa \
  --num_train_epochs 1 --num_ppo_epochs 1 --num_mini_batches 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 --local_rollout_forward_batch_size 1 \
  --num_sample_generations 0 --learning_rate 2e-6 --kl_coef 0.05 --max_length 512 --max_completion_length 256 \
  --gradient_checkpointing false --save_steps 1 --save_only_model true --seed 42 \
  --temperature 0.9 --top_p 1.0 --top_k 0 --deepspeed zero2 \
  --output_dir runs/ppo-fixed --create_checkpoint_symlink false --add_version false --report_to none \
  > runs/ppo-fixed.log 2>&1
echo "PPO_FIX_EXIT=$?"
grep -c "default values have been modified" runs/ppo-fixed.log
grep -oE "val/ratio.: [0-9.]+" runs/ppo-fixed.log | head -5
