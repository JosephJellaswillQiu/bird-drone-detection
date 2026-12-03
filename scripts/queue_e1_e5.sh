#!/usr/bin/env bash
# 等当前训练跑完，接着跑 E1（含鸟过采样）和 E5（1024 输入）。
#
#   nohup bash scripts/queue_e1_e5.sh > logs/queue_e1_e5.log 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=0

echo "=== $(date '+%F %T') 等待 GPU 空闲（当前队列跑完再开始）"
while pgrep -f "src/train[.]py" > /dev/null; do
  sleep 60
done
echo "=== $(date '+%F %T') GPU 空闲，开始"

run() {
  local name="$1"; shift
  if [ -f "runs/$name/weights/best.pt" ]; then
    echo "[skip] $name 已有权重"
    return 0
  fi
  echo "=== $(date '+%F %T') 开始 $name"
  "$PY" src/train.py --name "$name" "$@" 2>&1 | tail -3
  echo "=== $(date '+%F %T') 结束 $name"
}

run e1_oversample --data data/processed/data_e1.yaml \
    --model yolov8n.pt --imgsz 640 --batch 16 --epochs 100

run e5_img1024 --data data/processed/data.yaml \
    --model yolov8n.pt --imgsz 1024 --batch 8 --epochs 100

for n in e1_oversample e5_img1024; do
  if [ -f "runs/$n/weights/best.pt" ]; then
    "$PY" src/eval_map.py --weights "runs/$n/weights/best.pt" \
        --data data/processed/data.yaml --split test --name "${n}_test" --no-plots
    "$PY" src/eval_far.py --weights "runs/$n/weights/best.pt" --name "${n}_far"
  fi
done

echo "=== 全部完成 $(date '+%F %T')"
