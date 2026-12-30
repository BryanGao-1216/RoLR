#!/usr/bin/env bash
# End-to-end Mode B pipeline:
#   Step 1: 2-GPU FSDP2 BF16 LoRA SFT of Qwen3.5-9B on Stage 1 keyframes + CPU safetensors merge (in `work` env)
#   Step 2: 2-GPU vLLM TP=2 batched inference on all intermediate LIBERO frames (in `vllm` env)
#
# Usage:
#   bash scripts/run_mode_b.sh                    # full train + merge + full 273k-frame inference
#   STRIDE=2 bash scripts/run_mode_b.sh           # 2x faster intermediate-frame inference (still 0 stage offset)
#   SKIP_TRAIN=1 bash scripts/run_mode_b.sh       # skip training if outputs/annotator_merged_9b already exists
set -euo pipefail
cd "$(dirname "$0")/.."

CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
TRAIN_PY=${TRAIN_PY:-$CONDA_BASE/envs/work/bin/python}
VLLM_PY=${VLLM_PY:-$CONDA_BASE/envs/vllm/bin/python}

BASE_MODEL=${BASE_MODEL:-/home/gaowenbin/workspace/base_models/Qwen3.5-9B}
DATASET=${DATASET:-/home/gaowenbin/workspace/datasets/libero}
KEYFRAMES=${KEYFRAMES:-outputs/libero_reasoning/keyframes.jsonl}
LORA_DIR=${LORA_DIR:-outputs/annotator_lora_9b}
MERGED_DIR=${MERGED_DIR:-outputs/annotator_merged_9b}
OUT_DIR=${OUT_DIR:-outputs/libero_reasoning_mode_b}
NGPU=${NGPU:-$("$TRAIN_PY" -c "import torch; print(torch.cuda.device_count())")}
STRIDE=${STRIDE:-1}

if [ "${SKIP_TRAIN:-0}" != "1" ] && [ ! -f "$MERGED_DIR/config.json" ]; then
  echo "=== Step 1: LoRA SFT Qwen3.5-9B on $NGPU GPUs (FSDP2 BF16) + CPU merge ==="
  "$TRAIN_PY" -m torch.distributed.run --nproc-per-node "$NGPU" --master-port "${MASTER_PORT:-29511}" \
    scripts/train_annotator_lora.py \
    --base_model "$BASE_MODEL" \
    --dataset "$DATASET" \
    --keyframes "$KEYFRAMES" \
    --output_dir "$LORA_DIR" \
    --merge_out "$MERGED_DIR" \
    --epochs "${EPOCHS:-3}" \
    --batch_size "${BATCH_SIZE:-2}" \
    --grad_accum "${GRAD_ACCUM:-8}" \
    --lr "${LR:-1e-4}"
else
  echo "=== Step 1 skipped (using merged model: $MERGED_DIR) ==="
fi

echo "=== Step 2: Mode B batched vLLM inference (TP=$NGPU, stride=$STRIDE) ==="
"$VLLM_PY" -c "import av, pandas, pyarrow" 2>/dev/null || {
  echo "ERROR: $VLLM_PY is missing av/pandas/pyarrow. Install with:" >&2
  echo "  $VLLM_PY -m pip install av pandas pyarrow" >&2
  exit 1
}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
"$VLLM_PY" scripts/infer_mode_b.py \
  --model "$MERGED_DIR" \
  --dataset "$DATASET" \
  --keyframes "$KEYFRAMES" \
  --out "$OUT_DIR" \
  --backend vllm \
  --tp "$NGPU" \
  --batch_size "${INFER_BATCH_SIZE:-64}" \
  --stride "$STRIDE" "$@"
