#!/usr/bin/env bash
set -euo pipefail

cd /home/gaowenbin/workspace/projects/RoLR

CKPT=${1:-/home/gaowenbin/workspace/trained_models/rolr_libero_qwen35_0.8b/final}
N=${N:-25}   # LIBERO-plus 每个大类合计 N*4 条（默认 25*4 = 100 条/大类，共 700 条）

# 若评估中间 checkpoint（如 checkpoint-3000），自动补齐上级目录的 dataset_stats.json
if [ ! -f "$CKPT/dataset_stats.json" ] && [ -f "$(dirname "$CKPT")/dataset_stats.json" ]; then
  cp "$(dirname "$CKPT")/dataset_stats.json" "$CKPT/dataset_stats.json"
fi

# 1. 原版 LIBERO 全量评估（4 suites x 10 tasks x 50 episodes = 2,000 条）
OUT_LIBERO=${OUT_LIBERO:-outputs/eval/libero_rolr_qwen35_0.8b}
echo "===== RoLR LIBERO (full) ====="
OUT="$OUT_LIBERO" bash scripts/eval.sh libero "$CKPT"

# 2. LIBERO-plus 7 大类评估
OUT_PLUS=${OUT_PLUS:-outputs/eval/libero_plus_7cat_n$((N*4))}
for cat in \
  "Background Textures" \
  "Camera Viewpoints" \
  "Language Instructions" \
  "Light Conditions" \
  "Objects Layout" \
  "Robot Initial States" \
  "Sensor Noise"; do
  echo "===== RoLR LIBERO-plus: $cat ====="
  OUT="$OUT_PLUS" bash scripts/eval.sh libero_plus \
    "$CKPT" \
    --categories "$cat" \
    --max_tasks_per_suite "$N"
done

echo "===== Done ====="
echo "LIBERO summary     : $(pwd)/$OUT_LIBERO/summary.json"
echo "LIBERO-plus summary: $(pwd)/$OUT_PLUS/summary.json"
