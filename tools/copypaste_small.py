# -*- coding: utf-8 -*-
"""小目标 copy-paste 合成（实验 E2）。

把鸟从已有标注里裁出来，随机缩小后贴到 sky 类背景区域，生成新的训练图。
这是本题里对抗「鸟样本少、目标又小」的主要数据侧手段。

  python tools/copypaste_small.py --data-root data --per-image 2 --seed 0

产物：
  data/aug/copypaste/images/*.jpg|png
  data/aug/copypaste/labels/*.txt
  data/processed/splits/train_e2.txt   = train.txt + 合成图
  data/processed/data_e2.yaml          训练配置 E2 用
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    ensure_dir, log, read_yolo_label, read_csv, write_json, write_yolo_label,
)


def load_boxes(label_path, W, H):
    """归一化框 → 像素框 (cls, x1, y1, x2, y2)。"""
    out = []
    for cls, cx, cy, w, h in read_yolo_label(label_path):
        x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
        x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
        out.append((cls, x1, y1, x2, y2))
    return out


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def feather(w: int, h: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([1, 1, max(2, w - 2), max(2, h - 2)], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(w, h) / 10.0)))


def build_pool(meta, data_root: Path, min_side: int):
    """收集鸟的裁剪块，供合成使用。"""
    pool = []
    for m in meta:
        if m["split"] != "train" or int(m["n_bird"]) == 0:
            continue
        img_path = data_root / m["image"]
        lab_path = data_root / m["label"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            for cls, x1, y1, x2, y2 in load_boxes(lab_path, W, H):
                if cls != 1:
                    continue
                cw, ch = x2 - x1, y2 - y1
                if cw < min_side or ch < min_side:
                    continue
                crop = im.crop((int(x1), int(y1), int(x2), int(y2)))
                pool.append(crop)
    return pool


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="小目标 copy-paste 合成")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--per-image", type=int, default=2, help="每张图平均粘贴几个")
    ap.add_argument("--max-per-image", type=int, default=3)
    ap.add_argument("--min-side", type=int, default=12, help="鸟裁剪块的最小边长")
    ap.add_argument("--paste-range", nargs=2, type=int, default=[16, 96], help="粘贴后的边长范围（像素）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张，0 表示全部")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    data_root = Path(args.data_root).resolve()
    meta = read_csv(data_root / "processed" / "meta.csv")
    pool = build_pool(meta, data_root, args.min_side)
    if not pool:
        raise SystemExit("没有可用的鸟裁剪块：先确认 train 里有 bird 框，或调小 --min-side")
    log(f"[pool] 可粘贴的鸟块 {len(pool)} 个")

    out = data_root / "aug" / "copypaste"
    ensure_dir(out / "images")
    ensure_dir(out / "labels")

    train = [m for m in meta if m["split"] == "train"]
    if args.limit:
        train = train[: args.limit]

    made, added = 0, 0
    for m in train:
        src = data_root / m["image"]
        if not src.exists():
            continue
        with Image.open(src) as im0:
            im = im0.convert("RGB")
        W, H = im.size
        boxes = load_boxes(data_root / m["label"], W, H)
        k = rng.choice([max(0, args.per_image - 1), args.per_image, args.max_per_image])
        new_boxes = list(boxes)
        for _ in range(k):
            crop = rng.choice(pool)
            side = rng.randint(args.paste_range[0], args.paste_range[1])
            scale = side / max(crop.size)
            nw, nh = max(4, int(crop.width * scale)), max(4, int(crop.height * scale))
            if nw >= W - 4 or nh >= H - 4:
                continue
            placed = False
            for _try in range(8):
                px = rng.randint(2, max(3, W - nw - 2))
                py = rng.randint(2, max(3, H - nh - 2))
                cand = (px, py, px + nw, py + nh)
                if all(iou(cand, b[1:]) < 0.05 for b in new_boxes):
                    placed = True
                    break
            if not placed:
                continue
            patch = crop.resize((nw, nh), Image.LANCZOS)
            im.paste(patch, (px, py), feather(nw, nh))
            new_boxes.append((1, px, py, px + nw, py + nh))
            added += 1

        if len(new_boxes) == len(boxes):
            continue
        stem = f"{m['stem']}_cp"
        ext = Path(m["image"]).suffix.lower()
        im.save(out / "images" / f"{stem}{ext}", quality=95)
        norm = []
        for cls, x1, y1, x2, y2 in new_boxes:
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            norm.append((cls, min(max(cx, 0), 1), min(max(cy, 0), 1), min(bw, 1), min(bh, 1)))
        write_yolo_label(out / "labels" / f"{stem}.txt", norm)
        made += 1

    # 同 oversample：清单必须是绝对路径，否则 Ultralytics 按 CWD 去找图，全部读不到
    aug_lines = sorted((out / "images").glob("*"), key=lambda p: p.name)
    abs_lines = [p.as_posix() for p in aug_lines]
    base = (data_root / "processed" / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    all_lines = [ln for ln in base if ln.strip()] + abs_lines
    (data_root / "processed" / "splits" / "train_e2.txt").write_text(
        "\n".join(all_lines) + "\n", encoding="utf-8")

    yaml_src = (data_root / "processed" / "data.yaml").read_text(encoding="utf-8")
    (data_root / "processed" / "data_e2.yaml").write_text(
        yaml_src.replace("train: processed/splits/train.txt", "train: processed/splits/train_e2.txt"),
        encoding="utf-8")

    write_json(data_root / "processed" / "copypaste_report.json", {
        "source_images": len(train),
        "aug_images": made,
        "pasted_instances": added,
        "paste_range_px": args.paste_range,
        "seed": args.seed,
    })
    log(f"合成 {made} 张图，粘贴鸟 {added} 次")
    log(f"→ {out}  以及 processed/data_e2.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
