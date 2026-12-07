#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PWD/.cache/huggingface"
export MODELSCOPE_CACHE="$PWD/.cache/modelscope"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

root="$PWD/grpo-v2"
sft="$PWD/runs/sft-merged"
seed=42
main_steps=160
batch=16
rollout=32
checkpointing=false
eval_batch=64
gpu_log_pid=
printf '%s\n' "$$" > "$root/job.pid"
finish() {
  local exit_code=$?
  if [[ -n "$gpu_log_pid" ]]; then kill "$gpu_log_pid" 2>/dev/null || true; fi
  printf '%s exit=%s\n' "$(date -Is)" "$exit_code" > "$root/job.exit"
}
trap finish EXIT
status() { printf '[%s] %s\n' "$(date -Is)" "$1"; }

train() {
  local gpu="$1" arm="$2" phase="$3" steps="$4" save_every="$5"
  local run="$root/$phase-$arm"
  local dynamic=false
  if [[ "$arm" == dynamic ]]; then dynamic=true; fi
  local accumulation=$((16 / batch))
  if [[ -e "$run" || -e "$run.log" ]]; then printf 'Run exists: %s\n' "$run" >&2; return 1; fi
  CUDA_VISIBLE_DEVICES="$gpu" NPROC_PER_NODE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT="$((29870 + gpu))" \
    V2_REWARD_COUNTS="$run.scored.jsonl" swift rlhf \
      --rlhf_type grpo --model "$sft" --train_type lora --use_hf true \
      --torch_dtype bfloat16 --attn_impl sdpa --gradient_checkpointing "$checkpointing" \
      --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
      --dataset data/rollout.jsonl --split_dataset_ratio 0 --external_plugins "$root/count_reward.py" \
      --reward_funcs gsm_counted_numeric --loss_type grpo --beta 0.04 --temperature 0.9 \
      --dynamic_sample "$dynamic" --max_resample_times 2 \
      --num_generations 4 --generation_batch_size "$rollout" \
      --per_device_train_batch_size "$batch" --gradient_accumulation_steps "$accumulation" \
      --max_length 512 --max_completion_length 256 --max_steps "$steps" --learning_rate 5e-6 \
      --seed "$seed" --data_seed "$seed" --logging_steps 1 --report_to none \
      --use_vllm false --log_completions true --add_version false --output_dir "$run" \
      --create_checkpoint_symlink false --save_steps "$save_every" --save_total_limit 2 \
      > "$run.log" 2>&1 || return
  if [[ ! -s "$run/checkpoint-$steps/adapter_model.safetensors" ]]; then
    printf 'Missing final model: %s\n' "$run/checkpoint-$steps" >&2
    return 1
  fi
  ln -s "checkpoint-$steps" "$run/last"
}

train_pair() {
  local phase="$1" steps="$2" save_every="$3"
  local first second failures=0
  status "$phase: batch=$batch generation_batch=$rollout gradient_checkpointing=$checkpointing updates_per_arm=$steps"
  train 0 uniform "$phase" "$steps" "$save_every" &
  first=$!
  train 1 dynamic "$phase" "$steps" "$save_every" &
  second=$!
  wait "$first" || failures=1
  wait "$second" || failures=1
  return "$failures"
}

evaluate() {
  local gpu="$1" name="$2" split input
  local adapter=()
  if [[ "$name" != sft ]]; then adapter=(--adapter "$root/train-$name/last"); fi
  for split in dev holdout; do
    input=data/dev.jsonl
    if [[ "$split" == holdout ]]; then input="$root/holdout.jsonl"; fi
    CUDA_VISIBLE_DEVICES="$gpu" python generate.py eval --input "$input" \
      --output "$root/$name.$split.jsonl" --model "$sft" \
      --batch "$eval_batch" --tokens 256 --seed "$seed" "${adapter[@]}" \
      > "$root/$name.$split.eval.log" 2>&1
  done
}

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 > "$root/gpu.csv" &
gpu_log_pid=$!
python "$root/prepare_holdout.py" > "$root/holdout-setup.log" 2>&1 &
data_pid=$!
if ! train_pair pilot 8 8; then
  if ! grep -qE "OutOfMemoryError|CUDA out of memory" "$root"/pilot-*.log; then
    status "Pilot failed. See the two pilot logs."
    exit 1
  fi
  batch=8
  rollout=16
  checkpointing=true
  status "Pilot exceeded free memory. Applying the same smaller microbatch to both arms."
  train_pair pilot-compact 8 8
fi
wait "$data_pid"

train_pair train "$main_steps" 80
status "Both GRPO arms are complete. Evaluating development set and frozen holdout."
evaluate 0 uniform &
eval0=$!
evaluate 1 dynamic &
eval1=$!
eval_failed=0
wait "$eval0" || eval_failed=1
wait "$eval1" || eval_failed=1
if [[ "$eval_failed" == 1 ]]; then exit 1; fi

status "Evaluating the SFT baseline with the same decoding configuration."
CUDA_VISIBLE_DEVICES=0 python generate.py eval --input data/dev.jsonl --output "$root/sft.dev.jsonl" \
  --model "$sft" --batch "$eval_batch" --tokens 256 --seed "$seed" > "$root/sft.dev.eval.log" 2>&1
python parallel_eval.py --input "$root/holdout.jsonl" --output "$root/sft.holdout.jsonl" \
  --model "$sft" --batch "$eval_batch" --tokens 256 --seed "$seed" > "$root/sft.holdout.eval.log" 2>&1
python "$root/summarize.py" > "$root/report.log"
status "GRPO v2 evaluation complete. Summary: $root/summary.json"
