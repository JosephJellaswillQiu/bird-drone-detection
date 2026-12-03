#!/usr/bin/env bash
# 实验矩阵批量执行（E0–E3、E5–E8）。已完成的实验会自动跳过，中断后重跑只会补没跑的。
#
#   bash scripts/run_matrix.sh            # 全跑
#   bash scripts/run_matrix.sh e0 e1      # 只跑指定几个
#   bash scripts/run_matrix.sh eval e0    # 只对已有权重补评估
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs results

PY="${PYTHON:-python}"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; fi
export PYTHONUNBUFFERED=1

need_data() {
  local f="$1"
  if [ ! -f "$f" ]; then
    echo "[ERROR] 缺少 $f —— 先跑 tools/convert_to_yolo.py 与 tools/dedup_and_split.py"
    exit 2
  fi
}

train() {
  local name="$1"; shift
  if [ -f "runs/${name}/weights/best.pt" ]; then
    echo "[skip] ${name} 已有权重"
    return 0
  fi
  echo
  echo "=================== train ${name} ==================="
  "$PY" src/train.py --name "${name}" "$@" 2>&1 | tee "logs/train_${name}.log"
  local rc=${PIPESTATUS[0]}
  [ $rc -ne 0 ] && echo "[FAIL] ${name} 退出码 ${rc}，日志 logs/train_${name}.log"
  return 0
}

evaluate() {
  local name="$1"; local split="${2:-test}"
  local w="runs/${name}/weights/best.pt"
  if [ ! -f "$w" ]; then
    echo "[skip-eval] ${name} 没有权重"
    return 0
  fi
  echo "--- eval ${name} (${split}) ---"
  "$PY" src/eval_map.py --weights "$w" --name "${name}_${split}" --split "$split" \
      2>&1 | tee -a "logs/eval_${name}.log"
  "$PY" src/eval_far.py --weights "$w" --name "${name}_far" \
      2>&1 | tee -a "logs/eval_${name}.log"
}

run_one() {
  case "$1" in
    e0) need_data data/processed/data.yaml
        train e0_baseline --data data/processed/data.yaml --model yolov8n.pt --imgsz 640 --batch 16 ;;
    e1) need_data data/processed/data_e1.yaml
        train e1_cls_sample --data data/processed/data_e1.yaml --model yolov8n.pt --imgsz 640 --batch 16 ;;
    e2) need_data data/processed/data_e2.yaml
        train e2_copypaste --data data/processed/data_e2.yaml --model yolov8n.pt --imgsz 640 --batch 16 ;;
    e3) need_data data/processed/data_e2.yaml
        echo "[note] P2 头显存占用大，batch 减到 8；若 preflight 报 P2 配置 BAD，请改跑 imgsz 1024 对照"
        train e3_p2head --data data/processed/data_e2.yaml --model configs/models/yolov8n-p2.yaml \
              --imgsz 640 --batch 8 ;;
    e5) need_data data/processed/data_e2.yaml
        train e5_img1024 --data data/processed/data_e2.yaml --model yolov8n.pt --imgsz 1024 --batch 8 ;;
    e6) need_data data/processed/data_e2.yaml
        train e6_yolov8s --data data/processed/data_e2.yaml --model yolov8s.pt --imgsz 640 --batch 16 ;;
    e7) need_data data/processed/data_e2.yaml
        train e7_yolo11n --data data/processed/data_e2.yaml --model yolo11n.pt --imgsz 640 --batch 16 ;;
    e8) need_data data/processed/data_e2.yaml
        train e8_rtdetr_l --data data/processed/data_e2.yaml --model rtdetr-l.pt --imgsz 640 --batch 8 ;;
    *)
        echo "[warn] 未知实验 $1（可用：e0 e1 e2 e3 e5 e6 e7 e8 eval）" ;;
  esac
}

main() {
  local targets=()
  for a in "$@"; do
    case "$a" in
      all|matrix) targets=(e0 e1 e2 e3 e5 e6 e7 e8) ;;
      eval)       : ;;   # 由下面的 eval 段统一处理
      *)          targets+=("$a") ;;
    esac
  done
  if [ "$#" -eq 0 ]; then targets=(e0 e1 e2 e3 e5 e6 e7 e8); fi

  for t in "${targets[@]}"; do run_one "$t"; done

  for a in "$@"; do
    if [ "$a" = "eval" ]; then
      for n in e0_baseline e1_cls_sample e2_copypaste e3_p2head e5_img1024 e6_yolov8s e7_yolo11n e8_rtdetr_l; do
        evaluate "$n"
      done
    fi
  done

  echo
  echo "全部完成。汇总："
  for f in results/*.json; do
    [ -e "$f" ] || continue
    "$PY" - "$f" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
if "map50" in r:
    print(f"  {r['name']:22s} mAP50={r['map50']:.4f}  mAP50-95={r['map50_95']:.4f}")
elif "operating_point" in r and r.get("operating_point"):
    op = r["operating_point"]
    print(f"  {r['name']:22s} FAR={op['far']:.2%} @thr={op['threshold']:.2f}  bird检出={op['bird_detect_rate']:.2%}")
PY
  done
}

main "$@"
