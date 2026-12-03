# -*- coding: utf-8 -*-
"""画 YOLOv8 + P2 分支的结构示意图（报告 4.2 节的图）。

三列布局：Backbone | Neck | Detect Heads，只画水平与竖直箭头，避免交叉线。

    .venv/bin/python tools/draw_model_diagram.py --out data/processed/stats/figures/model.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot import setup_cjk  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/stats/figures/model.png")
    args = ap.parse_args(argv)

    setup_cjk()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    C_BACK, C_NECK, C_HEAD = "#dbe7f3", "#e8efdc", "#f6e2c8"
    C_P2 = "#f3c6c2"
    EDGE = "#4a4a4a"
    RED = "#c0392b"

    def box(x, y, w, h, text, fc, fs=8.8, ec=EDGE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1",
                                    linewidth=1.0, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, color=EDGE, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=1.15,
                                     color=color, linestyle=ls, shrinkA=0, shrinkB=0))

    ax.text(5.25, 5.12, "YOLOv8n 结构与本项目新增的 P2 检测分支（红色）",
            ha="center", fontsize=11.5)
    for x, t in ((1.05, "Backbone"), (3.45, "Neck（PAN-FPN）"), (6.05, "Detect Heads")):
        ax.text(x, 4.62, t, ha="center", fontsize=10.5)

    # 行：P5 / P4 / P3 / P2，自上而下
    Y = {"P5": 3.55, "P4": 2.65, "P3": 1.85, "P2": 1.05}
    BACK = {
        "P5": "Conv 1024 + C2f + SPPF\nP5/32",
        "P4": "Conv 512 + C2f\nP4/16",
        "P3": "Conv 256 + C2f\nP3/8",
        "P2": "Conv 128 + C2f\nP2/4",
    }
    NECK = {
        "P5": "SPPF 输出",
        "P4": "上采样 + Concat + C2f",
        "P3": "上采样 + Concat + C2f",
        "P2": "上采样 + Concat + C2f ★",
    }
    HEAD = {
        "P5": "P5 头\nstride 32",
        "P4": "P4 头\nstride 16",
        "P3": "P3 头\nstride 8",
        "P2": "P2 头 ★\nstride 4（新增）",
    }

    for k, y in Y.items():
        is_new = k == "P2"
        box(0.15, y, 1.75, 0.62, BACK[k], C_BACK)
        box(2.55, y, 1.95, 0.62, NECK[k], C_P2 if is_new else C_NECK,
            ec=RED if is_new else EDGE)
        box(5.25, y, 1.75, 0.62, HEAD[k], C_P2 if is_new else C_HEAD,
            ec=RED if is_new else EDGE)
        # backbone → neck、neck → head
        arrow(1.90, y + 0.31, 2.55, y + 0.31, color=RED if is_new else EDGE)
        arrow(4.50, y + 0.31, 5.25, y + 0.31, color=RED if is_new else EDGE)

    # backbone 内部自上而下
    for a, b in (("P5", "P4"), ("P4", "P3"), ("P3", "P2")):
        arrow(1.02, Y[a], 1.02, Y[b] + 0.62)
    # neck 自顶向下（上采样）
    for a, b in (("P5", "P4"), ("P4", "P3"), ("P3", "P2")):
        arrow(3.52, Y[a], 3.52, Y[b] + 0.62, color=RED if b == "P2" else EDGE,
              ls="--" if b == "P2" else "-")

    ax.text(0.15, 0.02,
            "说明\n"
            "· P2/4 特征图为 160×160，是 P3/8 的 4 倍；\n"
            "· 检测头由 3 个尺度增至 4 个，锚点数\n"
            "  从 8,500 增至 34,000；\n"
            "· 参数量 3.13 M → 2.93 M，但显存与\n"
            "  单帧耗时明显上升。",
            ha="left", va="bottom", fontsize=8.3, linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#fafafa", edgecolor="#cccccc"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
