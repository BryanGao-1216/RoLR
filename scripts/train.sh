#!/usr/bin/env bash
# 启动 RoLR LIBERO 训练（必须显式指定 GPU 和配置名）
# 用法:
#   GPUS=0,1 bash scripts/train.sh libero_action_think_3090
#   GPUS=4,5 MASTER_PORT=29611 bash scripts/train.sh libero_think_action_4090
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
: "${GPUS:?请指定 GPU，例如: GPUS=4,5 bash scripts/train.sh libero_think_action_4090}"
GPUS="${GPUS// /}"

TARGET="${1:?请指定配置名或路径，例如: GPUS=4,5 bash scripts/train.sh libero_think_action_4090}"
shift
CFG=$([ -f "$TARGET" ] && echo "$TARGET" || echo "configs/${TARGET}.yaml")

IFS=',' read -ra GPU_LIST <<< "$GPUS"
NGPU="${#GPU_LIST[@]}"
MASTER_PORT="${MASTER_PORT:-29500}"

export CUDA_VISIBLE_DEVICES="$GPUS"
echo "[train.sh] gpus=$GPUS (ngpu=$NGPU)  config=$CFG  port=$MASTER_PORT"

exec python -m torch.distributed.run \
  --nproc_per_node "$NGPU" \
  --master_port "$MASTER_PORT" \
  scripts/train_libero.py \
  --config "$CFG" \
  "$@"
