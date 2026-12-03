#!/usr/bin/env bash
# 导入 Kaggle「Bird vs Drone」(stealthknight) 并重建数据集。
#
# 这份数据有三个坑，脚本里都处理了：
#   1. 标注类别下标不可信（整个数据集几乎全写成 0），类别只能从文件名前缀取：
#      BT/DTR/... → B 开头是鸟，D 开头是无人机
#   2. 标注混用「检测框(5 字段)」和「分割多边形(>5 字段)」，后者取外接矩形
#   3. 文件名含空格和括号（"BT (1).jpg"），会被 Ultralytics 的清单解析切错，转换时清洗
#
#   bash scripts/import_bvbd.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
ZIP=data/raw/kaggle_bvbd.zip
RAW=data/raw/kaggle_bvbd

echo "== 1/5 解压"
if [ ! -d "$RAW/Dataset/train/images" ]; then
  [ -f "$ZIP" ] || { echo "找不到 $ZIP"; exit 1; }
  mkdir -p "$RAW"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$ZIP" -d "$RAW"
  else
    "$PY" -m zipfile -e "$ZIP" "$RAW"
  fi
fi
ls -1 "$RAW"

echo "== 2/5 备份旧数据集（保留 mix 版本的 meta/splits 以便复现旧结果）"
if [ -d data/processed ] && [ ! -d data/processed_oldmix ]; then
  cp -r data/processed data/processed_oldmix
  echo "   已备份到 data/processed_oldmix"
fi

echo "== 3/5 转换三个官方划分"
for split in train valid test; do
  case "$split" in
    valid) tag=val ;;
    *)     tag="$split" ;;
  esac
  echo "   --- $split -> bvbd_$tag"
  "$PY" tools/convert_to_yolo.py \
      --src-format yolo \
      --src "$RAW/Dataset/$split" \
      --images "$RAW/Dataset/$split/images" \
      --labels "$RAW/Dataset/$split/labels" \
      --src-names drone,bird \
      --class-from-prefix B:bird,D:drone \
      --skip-empty \
      --source-name bvbd \
      --out "data/stage/bvbd_$tag" \
      --mode hardlink
done

echo "== 4/5 去重 + 沿用官方划分"
"$PY" tools/dedup_and_split.py --data-root data \
    --stages data/stage/bvbd_train data/stage/bvbd_val data/stage/bvbd_test \
    --split-map bvbd_train=train,bvbd_val=val,bvbd_test=test \
    --dedup-threshold 4 --seed 0

echo "== 5/5 统计与派生子集"
"$PY" tools/data_stats.py --data-root data --plot || true
"$PY" tools/make_birdonly.py --data-root data
"$PY" tools/oversample_birds.py --data-root data --factor 1

echo
echo "完成。下一步："
echo "  CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/train.py --data data/processed/data.yaml \\"
echo "      --model yolov8n.pt --imgsz 640 --batch 16 --epochs 100 --name e0_real100"
