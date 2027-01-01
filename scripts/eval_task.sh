#!/usr/bin/env bash
# Evaluate a single LIBERO / LIBERO-plus suite & task for N episodes,
# recording complete per-frame inputs/outputs and rollout video.
#
# Usage:
#   # List tasks in a suite:
#   bash scripts/eval_task.sh <libero|libero_plus> <suite> --list
#
#   # Run N episodes of one task (by 0-based index or exact task name):
#   bash scripts/eval_task.sh <libero|libero_plus> <suite> <task_idx_or_name> <episodes> [checkpoint] [extra eval_libero args...]
#
# Examples:
#   bash scripts/eval_task.sh libero libero_spatial 0 5
#   bash scripts/eval_task.sh libero libero_10 2 3 /home/gaowenbin/workspace/trained_models/rolr_libero_qwen35_0.8b/final
#   GPU=1 OUT=outputs/eval_debug bash scripts/eval_task.sh libero_plus libero_spatial 0 2
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 3 ]; then
  echo "Usage:" >&2
  echo "  $0 <libero|libero_plus> <suite> --list" >&2
  echo "  $0 <libero|libero_plus> <suite> <task_idx_or_name> <episodes> [checkpoint] [extra args...]" >&2
  exit 1
fi

B=$1
if [ "$B" = "libero-plus" ]; then B=libero_plus; fi
if [ "$B" != "libero" ] && [ "$B" != "libero_plus" ]; then
  echo "ERROR: benchmark must be libero or libero_plus (got: $B)" >&2
  exit 1
fi
SUITE=$2
shift 2

ENVS=$(realpath -m "${ENVS:-envs}")
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
LIBERO_PLUS_ROOT=${LIBERO_PLUS_ROOT:-/home/gaowenbin/workspace/benchmarks/LIBERO-plus}

if [ -z "${SERVE:-}" ]; then
  if [ -x "$ENVS/serve/bin/python" ]; then
    SERVE=$ENVS/serve/bin/python
  elif [ -x "$CONDA_BASE/envs/vllm/bin/python" ]; then
    SERVE=$CONDA_BASE/envs/vllm/bin/python
  else
    SERVE=$(command -v python)
  fi
fi

if [ -z "${SIM:-}" ]; then
  if [ -x "$ENVS/$B/bin/python" ]; then
    SIM=$ENVS/$B/bin/python
  elif [ "$B" = libero_plus ] && [ -x "$CONDA_BASE/envs/libero-pro/bin/python" ]; then
    SIM=$CONDA_BASE/envs/libero-pro/bin/python
  elif [ "$B" = libero ] && [ -x "$CONDA_BASE/envs/work/bin/python" ]; then
    SIM=$CONDA_BASE/envs/work/bin/python
  else
    SIM=$(command -v python)
  fi
fi

[ -x "$SERVE" ] || { echo "SERVE python not found: $SERVE" >&2; exit 1; }
[ -x "$SIM" ] || { echo "SIM python not found: $SIM" >&2; exit 1; }

export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}

if [ "$B" = libero_plus ]; then
  [ -d "$LIBERO_PLUS_ROOT/libero/libero" ] || { echo "LIBERO-plus repo not found: $LIBERO_PLUS_ROOT" >&2; exit 1; }
  export LIBERO_PLUS_ROOT
  export LIBERO_BENCHMARK_ROOT="$LIBERO_PLUS_ROOT/libero/libero"
  export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-/tmp/libero_plus_config}
  export PYTHONPATH="$LIBERO_PLUS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi

# Quick mode: list task indices and names in the suite without loading vLLM
if [ "$1" = "--list" ]; then
  echo N | "$SIM" scripts/eval_libero.py --model . --suites "$SUITE" --list_tasks
  exit 0
fi

TASK=$1
EPISODES=${2:?missing <episodes> count}
shift 2

if [ $# -ge 1 ] && [[ $1 != --* ]]; then
  CKPT=$(realpath "$1")
  shift 1
elif [ -f "/home/gaowenbin/workspace/trained_models/rolr_libero_qwen35_0.8b/final/dataset_stats.json" ]; then
  CKPT="/home/gaowenbin/workspace/trained_models/rolr_libero_qwen35_0.8b/final"
elif [ -f "outputs/rolr_libero_qwen35_0.8b/final/dataset_stats.json" ]; then
  CKPT=$(realpath "outputs/rolr_libero_qwen35_0.8b/final")
else
  CKPT=$(realpath "outputs/$B/final")
fi

# Auto-copy dataset_stats.json for intermediate checkpoints (e.g. checkpoint-3000)
if [ ! -f "$CKPT/dataset_stats.json" ] && [ -f "$(dirname "$CKPT")/dataset_stats.json" ]; then
  cp "$(dirname "$CKPT")/dataset_stats.json" "$CKPT/dataset_stats.json"
fi

K=${PLAN_AHEAD:-3}
GPU=${GPU:-0}
SAFE_TASK=$(echo "$TASK" | tr '/, ' '___')
OUT=${OUT:-outputs/eval_record/${B}_${SUITE}_${SAFE_TASK}_n${EPISODES}}
mkdir -p "$OUT"

FLAGS=(
  --model "$CKPT"
  --server_python "$SERVE"
  --suites "$SUITE"
  --task "$TASK"
  --episodes "$EPISODES"
  --repeat_init_states
  --plan_ahead "$K"
  --gpu_mem "${GPU_MEM:-0.4}"
  --log_dir "$OUT"
  --record
  --overwrite
)
if [ "$K" -gt 0 ]; then FLAGS+=(--plan_ahead_prefix); fi
if [ "${REALTIME:-1}" = "1" ]; then FLAGS+=(--realtime); fi

echo "${B^^} single-task record: suite=$SUITE task=$TASK episodes=$EPISODES gpu=$GPU"
echo "  ckpt=$CKPT"
echo "  sim=$SIM serve=$SERVE"
echo "  out=$OUT"

echo N | "$SIM" -c "import sys; sys.path.insert(0, '.'); from policy.evaluator import _ensure_libero_config; _ensure_libero_config(); import libero.libero.envs.env_wrapper" >/dev/null || {
  echo "ERROR: Failed to import LIBERO/robosuite in $SIM." >&2
  exit 1
}

CUDA_VISIBLE_DEVICES="$GPU" RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
  "$SIM" scripts/eval_libero.py "${FLAGS[@]}" "$@"
