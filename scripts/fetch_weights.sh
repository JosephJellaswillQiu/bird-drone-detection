#!/usr/bin/env bash
# 下载预训练权重。优先 hf-mirror（国内快 40 倍以上），失败再回落到 GitHub。
#
#   bash scripts/fetch_weights.sh
#   HF_MIRROR=https://hf-mirror.com TAG=v8.4.0 bash scripts/fetch_weights.sh
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
TAG="${TAG:-v8.4.0}"
GH="https://github.com/ultralytics/assets/releases/download/${TAG}"

# 文件名 → hf-mirror 上的 repo
repo_for() {
  case "$1" in
    yolov8*.pt)  echo "Ultralytics/YOLOv8" ;;
    yolo11*.pt)  echo "Ultralytics/YOLO11" ;;
    rtdetr*.pt)  echo "Ultralytics/RT-DETR" ;;
    *)           echo "" ;;
  esac
}

FILES="${*:-yolov8n.pt yolov8s.pt yolo11n.pt rtdetr-l.pt}"

fail=0
for f in $FILES; do
  if [ -s "$f" ]; then
    printf '[skip] %-14s 已存在 %s\n' "$f" "$(du -h "$f" | cut -f1)"
    continue
  fi

  ok=0
  repo=$(repo_for "$f")
  if [ -n "$repo" ]; then
    url="$MIRROR/$repo/resolve/main/$f"
    printf '[get ] %-14s <- hf-mirror\n' "$f"
    if curl -sL --fail --max-time 600 -o "$f.part" "$url"; then
      mv "$f.part" "$f"; ok=1
    else
      rm -f "$f.part"
    fi
  fi

  if [ "$ok" -eq 0 ]; then
    printf '[get ] %-14s <- github（慢，耐心等）\n' "$f"
    if curl -sL --fail --max-time 1800 -C - -o "$f.part" "$GH/$f"; then
      mv "$f.part" "$f"; ok=1
    else
      rm -f "$f.part"
    fi
  fi

  if [ "$ok" -eq 1 ]; then
    printf '        OK %s\n' "$(du -h "$f" | cut -f1)"
  else
    printf '        FAIL %s 下载失败\n' "$f"
    fail=$((fail + 1))
  fi
done

echo
ls -lh ./*.pt 2>/dev/null | awk '{printf "  %-14s %s\n", $9, $5}'
exit "$fail"
