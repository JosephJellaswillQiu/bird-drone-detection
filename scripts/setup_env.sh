#!/usr/bin/env bash
# 在 GPU 服务器上创建隔离环境并安装依赖。
#
# 所有东西都留在本项目目录内（.venv），不碰系统 Python，也不改别人的 conda 环境。
#
#   bash scripts/setup_env.sh
#   TORCH_CUDA=cu118 bash scripts/setup_env.sh
#   # 复用已有 conda 环境里的 torch，只补装 ultralytics（省掉 848MB 下载）：
#   BASE_PYTHON=/path/to/env/bin/python SYSTEM_SITE_PACKAGES=1 SKIP_TORCH=1 \
#     PIP_INDEX=https://mirror.sjtu.edu.cn/pypi/web/simple bash scripts/setup_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE_PYTHON="${BASE_PYTHON:-python3}"
PIP_INDEX="${PIP_INDEX:-}"
TORCH_CUDA="${TORCH_CUDA:-cu121}"
SYS_SITE="${SYSTEM_SITE_PACKAGES:-0}"
SKIP_TORCH="${SKIP_TORCH:-0}"
VENV="$ROOT/.venv"

PIP_ARGS=()
if [ -n "$PIP_INDEX" ]; then
  PIP_ARGS+=(-i "$PIP_INDEX")
  echo "== pip 使用镜像 $PIP_INDEX"
fi

echo "== 项目目录 $ROOT"
echo "== 基础解释器 $BASE_PYTHON"
"$BASE_PYTHON" -c 'import sys; print("   ", sys.version.split()[0], sys.prefix)'

if [ -d "$VENV" ]; then
  echo "== 复用已有虚拟环境 $VENV"
else
  if [ "$SYS_SITE" = "1" ]; then
    echo "== 创建虚拟环境（继承基础环境 site-packages，复用其中已装的 torch）"
    "$BASE_PYTHON" -m venv --system-site-packages "$VENV"
  else
    echo "== 创建独立虚拟环境"
    "$BASE_PYTHON" -m venv "$VENV"
  fi
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c 'import sys; print("== venv python", sys.version.split()[0])'

python -m pip install -U pip wheel --quiet "${PIP_ARGS[@]}"

if [ "$SKIP_TORCH" = "1" ]; then
  echo "== 跳过 torch 安装（复用基础环境里的版本）"
else
  echo "== 安装 torch（$TORCH_CUDA）"
  python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
fi

echo "== 安装其余依赖"
python -m pip install -r requirements.txt "${PIP_ARGS[@]}"

echo
echo "== 自检"
python - <<'PY'
try:
    import torch
    print("torch", torch.__version__, "| cuda", torch.version.cuda,
          "| available", torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU{i}: {p.name}  {p.total_memory / 2**30:.1f}GB  sm_{p.major}{p.minor}")
    else:
        print("  !! CUDA 不可用：检查驱动版本与 TORCH_CUDA 是否匹配")
except ImportError:
    print("!! torch 未安装")
try:
    import ultralytics
    print("ultralytics", ultralytics.__version__)
except ImportError:
    print("!! ultralytics 未安装")
PY

echo
echo "完成。接下来："
echo "  source .venv/bin/activate"
echo "  python tools/preflight.py --data-root data"
