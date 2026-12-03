#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(dirname "$PROJECT")"
cd "$PROJECT"

GPU_IDS=(0 1 2 3 4 5 6 7)
TASKS=(EPM ASI HLD OCR ACR ATR STU FPD OJR CRR SSR REC)

# ===== Edit model and dataset paths here =====
MODEL_PATH="$ROOT/models/Qwen3-VL-8B-Instruct"
SIGLIP_PATH="$ROOT/models/siglip2-so400m-patch16-384"
ANNO_PATH="$ROOT/datasets/OVOBench/ovo_bench_new.json"
VIDEO_DIR="$ROOT/datasets/OVOBench/data/src_videos"
REFERENCE_BANK="$PROJECT/reference_bank/llava-video-academic-balanced-16384.npz"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ROOT/.cache/huggingface"
export DECORD_EOF_RETRY_MAX=20480
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

run_sharded_eval() {
  local -a common=("$@")
  local num_shards=${#GPU_IDS[@]}
  local -a pids=()
  local rank pid failed=0 remaining

  for rank in "${!GPU_IDS[@]}"; do
    echo "worker $rank/$num_shards -> GPU ${GPU_IDS[$rank]}"
    python -m CIAct.eval.ovobench.eval_ovobench "${common[@]}" \
      --num_shards "$num_shards" --gpu_id "${GPU_IDS[$rank]}" \
      --shard_idx "$rank" &
    pids+=("$!")
  done

  remaining=${#pids[@]}
  while ((remaining > 0)); do
    if ! wait -n; then
      failed=1
      break
    fi
    remaining=$((remaining - 1))
  done
  if ((failed)); then
    echo "A shard failed; terminating remaining workers." >&2
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    return 1
  fi

  python -m CIAct.eval.ovobench.eval_ovobench "${common[@]}" \
    --num_shards "$num_shards" --merge_only
}

BR_TASKS=()
F_TASKS=()
for task in "${TASKS[@]}"; do
  case "$task" in
    EPM|ASI|HLD|OCR|ACR|ATR|STU|FPD|OJR) BR_TASKS+=("$task") ;;
    CRR|SSR|REC) F_TASKS+=("$task") ;;
    *) echo "Unknown OVO-Bench task in TASKS: $task" >&2; exit 2 ;;
  esac
done

COMMON_ARGS=(
  --backbone qwen3vl --model_path "$MODEL_PATH"
  --qwen_answer_input_mode images
  --similarity_backend siglip2 --siglip_path "$SIGLIP_PATH"
  --anno_path "$ANNO_PATH" --video_dir "$VIDEO_DIR"
  --reference_bank "$REFERENCE_BANK"
  --frame_feature_cache_dir "$PROJECT/cache/ovobench-siglip2-frame-features"
  --result_dir "$PROJECT/results/ovobench-qwen3vl"
  --cusum_c 0.1 --cusum_decay 0.95
  --time_half_life 40 --time_weight_floor 0.3
  --resume
)

BR_COMMON=(
  "${COMMON_ARGS[@]}"
  --suite backward_realtime
  --tasks "${BR_TASKS[@]}"
  --cusum_h 20
  --cusum_sigma_floor 0.01
)

F_COMMON=(
  "${COMMON_ARGS[@]}"
  --suite forward
  --tasks "${F_TASKS[@]}"
  --cusum_h 20
  --sigma_floor 0.01
)

if ((${#BR_TASKS[@]})); then
  echo "[OVOBench] backward/realtime tasks: ${BR_TASKS[*]}"
  run_sharded_eval "${BR_COMMON[@]}"
else
  echo "[OVOBench] skipping backward/realtime (no selected tasks)"
fi

if ((${#F_TASKS[@]})); then
  echo "[OVOBench] forward tasks: ${F_TASKS[*]}"
  run_sharded_eval "${F_COMMON[@]}"
else
  echo "[OVOBench] skipping forward (no selected tasks)"
fi
