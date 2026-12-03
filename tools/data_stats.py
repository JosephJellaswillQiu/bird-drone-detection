# -*- coding: utf-8 -*-
"""数据集统计：数字进 stats.json，图进 figures/data_stats.png。

  python tools/data_stats.py --data-root data --plot

不装 matplotlib 也能跑（只输出 CSV/JSON），服务器上装了就会出四联图。
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, log, read_csv, write_json  # noqa: E402


def collect(meta, data_root: Path):
    rows = []
    for m in meta:
        label = data_root / m["label"]
        boxes = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) == 5:
                    boxes.append((int(float(p[0])), float(p[3]), float(p[4])))
        for cls, w, h in boxes:
            rows.append({"split": m["split"], "cls": cls, "area": w * h, "w": w, "h": h})
    return rows


def summarize(rows, meta):
    out = {"per_split": {}, "box_area_quantiles": {}, "per_image_targets": {}}
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        imgs = [m for m in meta if m["split"] == split]
        out["per_split"][split] = {
            "images": len(imgs),
            "boxes": len(sub),
            "drone_boxes": sum(1 for r in sub if r["cls"] == 0),
            "bird_boxes": sum(1 for r in sub if r["cls"] == 1),
            "images_with_drone": sum(1 for m in imgs if int(m["n_drone"]) > 0),
            "images_with_bird": sum(1 for m in imgs if int(m["n_bird"]) > 0),
            "images_empty": sum(1 for m in imgs if int(m["n_drone"]) + int(m["n_bird"]) == 0),
            "sequences": len({m["seq"] for m in imgs}),
        }
        counts = Counter(int(m["n_drone"]) + int(m["n_bird"]) for m in imgs)
        out["per_image_targets"][split] = {str(k): v for k, v in sorted(counts.items())}

    for cls, name in enumerate(["drone", "bird"]):
        areas = sorted(r["area"] for r in rows if r["cls"] == cls)
        if not areas:
            out["box_area_quantiles"][name] = {}
            continue
        a = np.asarray(areas)
        out["box_area_quantiles"][name] = {
            "n": int(a.size),
            "p10": float(np.percentile(a, 10)),
            "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)),
            "frac_below_32px_sq": float((a * 640 * 640 < 32 * 32).mean()),
        }
    return out


def plot(rows, meta, out_png: Path) -> None:
    from _plot import setup_cjk
    setup_cjk()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        log(f"[warn] 未安装 matplotlib，跳过绘图：{e}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)
    splits = ["train", "val", "test"]

    ax = axes[0][0]
    d = [sum(1 for m in meta if m["split"] == s and int(m["n_drone"]) > 0) for s in splits]
    b = [sum(1 for m in meta if m["split"] == s and int(m["n_bird"]) > 0) for s in splits]
    x = np.arange(len(splits))
    ax.bar(x - 0.2, d, 0.4, label="含无人机")
    ax.bar(x + 0.2, b, 0.4, label="含鸟")
    ax.set_xticks(x, splits)
    ax.set_ylabel("图像数")
    ax.set_title("各划分的正样本图像数")
    ax.legend()

    ax = axes[0][1]
    for cls, name, color in [(0, "drone", "#3b6fb6"), (1, "bird", "#c0504d")]:
        a = [r["area"] for r in rows if r["cls"] == cls]
        if a:
            ax.hist(np.sqrt(np.asarray(a)), bins=40, alpha=0.55, label=name, color=color)
    ax.set_xlabel("框边长 sqrt(归一化面积)")
    ax.set_ylabel("框数")
    ax.set_title("目标尺度分布（看小目标占比）")
    ax.legend()

    ax = axes[1][0]
    cnt = [int(m["n_drone"]) + int(m["n_bird"]) for m in meta if m["split"] == "train"]
    ax.hist(cnt, bins=range(0, max(cnt + [1]) + 2), align="left", color="#7f7f7f")
    ax.set_xlabel("每图目标数")
    ax.set_ylabel("图像数")
    ax.set_title("训练集每图目标数")

    ax = axes[1][1]
    # 原来这里画"各划分的序列数"，但这批数据没有序列元数据（每个划分都只有 1 个），
    # 画出来全是 1，没有信息量。改成各类别的框数，能直接看出类别不平衡。
    dn = [sum(1 for r in rows if r["split"] == s and r["cls"] == 0) for s in splits]
    bd = [sum(1 for r in rows if r["split"] == s and r["cls"] == 1) for s in splits]
    x = np.arange(len(splits))
    ax.bar(x - 0.2, dn, 0.4, label="drone 框", color="#3b6fb6")
    ax.bar(x + 0.2, bd, 0.4, label="bird 框", color="#c0504d")
    ax.set_xticks(x, splits)
    ax.set_ylabel("标注框数")
    ax.set_title("各划分的类别框数")
    ax.legend()

    fig.tight_layout()
    ensure_dir(out_png.parent)
    fig.savefig(out_png)
    log(f"[plot] {out_png}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="数据集统计")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--meta", default=None, help="默认 <data-root>/processed/meta.csv")
    ap.add_argument("--out", default=None, help="默认 <data-root>/processed/stats")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    meta_path = Path(args.meta) if args.meta else data_root / "processed" / "meta.csv"
    out_dir = Path(args.out) if args.out else data_root / "processed" / "stats"
    if not meta_path.exists():
        raise SystemExit(f"找不到 {meta_path}，先跑 dedup_and_split.py")

    meta = read_csv(meta_path)
    rows = collect(meta, data_root)
    summary = summarize(rows, meta)
    summary["totals"] = {"images": len(meta), "boxes": len(rows)}
    write_json(out_dir / "stats.json", summary)

    log(f"总计 {len(meta)} 张图 / {len(rows)} 个框")
    for split, s in summary["per_split"].items():
        log(f"  {split:5s} 图 {s['images']:5d}  drone框 {s['drone_boxes']:5d}  bird框 {s['bird_boxes']:5d}")
    for name, q in summary["box_area_quantiles"].items():
        if q:
            log(f"  {name:5s} 框 n={q['n']:5d}  面积中位数 {q['p50']:.5f}  小框占比 {q['frac_below_32px_sq']:.2%}")

    if args.plot:
        plot(rows, meta, out_dir / "figures" / "data_stats.png")
    log(f"→ {out_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
