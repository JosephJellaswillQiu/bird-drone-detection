#!/usr/bin/env bash
# E0 之后的对照实验：P2 小目标头 + YOLOv8s 容量对照。
# 串行跑，避免两张任务抢同一张卡。
#
#   nohup bash scripts/queue_e3_e6.sh > logs/queue_e3_e6.log 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=0

run() {
  local name="$1"; shift
  if [ -f "runs/$name/weights/best.pt" ]; then
    echo "[skip] $name 已有权重"
    return 0
  fi
  echo "=== $(date '+%F %T') 开始 $name"
  "$PY" src/train.py --name "$name" "$@" 2>&1 | tail -5
  echo "=== $(date '+%F %T') 结束 $name"
}

run e3_p2 --data data/processed/data.yaml --model configs/models/yolov8n-p2.yaml \
    --imgsz 640 --batch 8 --epochs 100

run e6_yolov8s --data data/processed/data.yaml --model yolov8s.pt \
    --imgsz 640 --batch 16 --epochs 100

# 跑完直接出评估
for n in e3_p2 e6_yolov8s; do
  if [ -f "runs/$n/weights/best.pt" ]; then
    "$PY" src/eval_map.py --weights "runs/$n/weights/best.pt" \
        --data data/processed/data.yaml --split test --name "${n}_test" --no-plots
    "$PY" src/eval_far.py --weights "runs/$n/weights/best.pt" --name "${n}_far"
  fi
done

echo "=== 全部完成 $(date '+%F %T')"
