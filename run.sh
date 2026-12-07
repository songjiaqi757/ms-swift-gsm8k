#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
export SEED="${SEED:-42}"
GPUS="${GPUS:-0,1}"
FIRST_GPU="${GPUS%%,*}"
TOKENS="${TOKENS:-256}"
SFT_MODEL="$PWD/runs/sft-merged"
mkdir -p runs

missing() { printf 'Missing %s\n' "$1" >&2; exit 1; }
require_file() { [[ -s "$1" ]] || missing "$1"; }
require_dir() { [[ -d "$1" ]] || missing "$1"; }

train() {
  local name="$1" action="$2"
  shift 2
  if [[ -e "runs/$name" || -e "runs/$name.log" ]]; then
    printf 'Run already exists: runs/%s. Use a fresh run name or move the previous run and log.\n' "$name" >&2
    exit 1
  fi
  CUDA_VISIBLE_DEVICES="$GPUS" NPROC_PER_NODE="${TRAIN_PROCESSES:-2}" swift "$action" \
    --use_hf true --torch_dtype bfloat16 --attn_impl sdpa \
    --seed "$SEED" --data_seed "$SEED" --logging_steps 1 --report_to none \
    --split_dataset_ratio 0 --add_version false --output_dir "runs/$name" \
    --create_checkpoint_symlink false --save_total_limit 2 "$@" 2>&1 | tee "runs/$name.log"

  # Swift 3.12.6 attempts to link a missing best checkpoint when evaluation is disabled.
  local checkpoint="" candidate
  for candidate in "runs/$name"/checkpoint-*; do
    [[ -d "$candidate" && "${candidate##*-}" =~ ^[0-9]+$ ]] || continue
    if [[ -z "$checkpoint" ]] || (( ${candidate##*-} > ${checkpoint##*-} )); then
      checkpoint="$candidate"
    fi
  done
  [[ -n "$checkpoint" ]] || missing "a saved checkpoint in runs/$name"
  ln -s "${checkpoint##*/}" "runs/$name/last"
}

case "${1:-}" in
  sft)
    require_file data/sft.jsonl
    train sft sft --model "$BASE_MODEL" --train_type lora --dataset data/sft.jsonl \
      --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
      --num_train_epochs 1 --max_length 768 --learning_rate 1e-4 \
      --per_device_train_batch_size 4 --gradient_accumulation_steps 4 --save_steps 50
    ;;
  merge)
    require_dir runs/sft/last
    CUDA_VISIBLE_DEVICES="$FIRST_GPU" swift export --adapters "$PWD/runs/sft/last" \
      --use_hf true --merge_lora true --output_dir "$SFT_MODEL"
    ;;
  grpo)
    require_dir "$SFT_MODEL"
    require_file data/rollout.jsonl
    kind="${2:-}"
    case "$kind" in numeric|shaped) ;; *) exit 2 ;; esac
    steps="${3:-80}"
    name="${4:-grpo-$kind}"
    train "$name" rlhf --rlhf_type grpo --model "$SFT_MODEL" --train_type lora \
      --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
      --dataset data/rollout.jsonl --external_plugins "$PWD/reward.py" \
      --reward_funcs "gsm_$kind" --loss_type grpo --beta 0.04 --temperature 0.9 \
      --num_generations 4 --per_device_train_batch_size 2 --gradient_accumulation_steps 4 \
      --max_length 512 --max_completion_length "$TOKENS" --max_steps "$steps" \
      --learning_rate 5e-6 --save_steps "${GRPO_SAVE_STEPS:-20}" \
      --use_vllm false --log_completions true
    ;;
  mine)
    require_dir "$SFT_MODEL"
    for split in rm_mine rm_dev; do
      require_file "data/$split.jsonl"
      CUDA_VISIBLE_DEVICES="$FIRST_GPU" python generate.py mine \
        --input "data/$split.jsonl" --output "data/$split.pairs.jsonl" \
        --model "$SFT_MODEL" --samples "${MINE_SAMPLES:-4}" --batch "${MINE_BATCH:-8}" \
        --tokens "$TOKENS" --seed "$SEED"
    done
    ;;
  rm)
    require_dir "$SFT_MODEL"
    require_file data/rm_mine.pairs.jsonl
    require_file data/rm_dev.pairs.jsonl
    train rm rlhf --rlhf_type rm --model "$SFT_MODEL" --train_type full \
      --dataset data/rm_mine.pairs.jsonl --val_dataset data/rm_dev.pairs.jsonl \
      --num_train_epochs 1 --max_length 768 --learning_rate 1e-5 \
      --per_device_train_batch_size 1 --per_device_eval_batch_size 2 \
      --gradient_accumulation_steps 4 --center_rewards_coefficient 0.01 \
      --eval_strategy epoch --save_strategy epoch --save_only_model true
    ;;
  ppo)
    require_dir "$SFT_MODEL"
    require_dir runs/rm/last
    require_file data/ppo.jsonl
    ppo_data=data/ppo.jsonl
    name="${2:-ppo}"
    if [[ "$name" == ppo-smoke ]]; then
      ppo_data=data/ppo-smoke.jsonl
      head -n 16 data/ppo.jsonl > "$ppo_data"
    fi
    ds=()
    if [[ "${PPO_ZERO2:-1}" == 1 ]]; then ds=(--deepspeed zero2); fi
    train "$name" rlhf --rlhf_type ppo --model "$SFT_MODEL" --ref_model "$SFT_MODEL" \
      --reward_model "$PWD/runs/rm/last" --train_type full --dataset "$ppo_data" \
      --num_train_epochs 1 --num_ppo_epochs 1 --num_mini_batches 1 \
      --per_device_train_batch_size 1 --gradient_accumulation_steps "${PPO_ACCUMULATION:-4}" \
      --local_rollout_forward_batch_size 1 --num_sample_generations 0 \
      --learning_rate 2e-6 --kl_coef 0.05 --max_length 512 \
      --max_completion_length "$TOKENS" --gradient_checkpointing false \
      --save_steps "${PPO_SAVE_STEPS:-2}" --save_only_model true ${ds[@]+"${ds[@]}"}
    ;;
  eval)
    run="${2:-}"
    split="${3:-dev}"
    case "$split" in dev|test) ;; *) exit 2 ;; esac
    require_file "data/$split.jsonl"
    extra=()
    case "$run" in
      base) model="$BASE_MODEL" ;;
      sft) model="$SFT_MODEL"; require_dir "$model" ;;
      grpo-*) model="$SFT_MODEL"; require_dir "runs/$run/last"; extra=(--adapter "$PWD/runs/$run/last") ;;
      ppo*) model="$PWD/runs/$run/last"; require_dir "$model" ;;
      *) exit 2 ;;
    esac
    mkdir -p runs/.locks
    (
      flock -x 9
      result="runs/$run.$split.jsonl"
      metrics="runs/$run.$split.metrics.json"
      if [[ -s "$result" && -s "$metrics" ]]; then
        printf 'Evaluation already complete: %s %s\n' "$run" "$split"
        exit 0
      fi
      CUDA_VISIBLE_DEVICES="$FIRST_GPU" python generate.py eval --model "$model" ${extra[@]+"${extra[@]}"} \
        --input "data/$split.jsonl" --output "$result" \
        --batch "${EVAL_BATCH:-16}" --tokens "$TOKENS" --seed "$SEED"
    ) 9>"runs/.locks/$run.$split.lock"
    ;;
  *)
    printf 'Usage: bash run.sh {sft|merge|grpo numeric|grpo shaped|mine|rm|ppo|eval RUN [dev|test]}\n' >&2
    exit 2
    ;;
esac
