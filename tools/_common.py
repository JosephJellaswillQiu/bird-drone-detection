# -*- coding: utf-8 -*-
"""Shared helpers for the bird/drone detection pipeline.

所有 CSV 清单里的路径一律写成「相对数据集根目录的 POSIX 路径」，
这样仓库从 Windows 拷到 Linux 服务器后不需要改任何路径。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CLASSES = ["drone", "bird"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

INDEX_FIELDS = [
    "stem", "image", "label", "source", "seq",
    "n_drone", "n_bird", "width", "height",
]
META_FIELDS = INDEX_FIELDS + ["split", "phash"]


def log(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str, code: int = 1):
    print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def rel_posix(path, root) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def read_csv(path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path, obj) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_yolo_label(path) -> list[tuple[int, float, float, float, float]]:
    """读取 YOLO txt，返回 [(cls, cx, cy, w, h), ...]，坐标为归一化值。

    同时兼容两种行格式：
      5 个字段   cls cx cy w h              —— 检测框
      >5 且为奇数 cls x1 y1 x2 y2 ...        —— 分割多边形，这里取其外接矩形
    数据集里两种混用很常见（Bird vs Drone 那份就是），不兼容的话会静默丢标注。
    """
    boxes = []
    p = Path(path)
    if not p.exists():
        return boxes
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        try:
            c = int(float(parts[0]))
        except ValueError:
            log(f"[warn] {p.name}:{ln} 无法解析类别，跳过")
            continue

        if len(parts) == 5:
            try:
                cx, cy, w, h = (float(x) for x in parts[1:])
            except ValueError:
                log(f"[warn] {p.name}:{ln} 无法解析坐标，跳过")
                continue
            boxes.append((c, cx, cy, w, h))
        elif len(parts) > 5 and (len(parts) - 1) % 2 == 0:
            try:
                xy = [float(x) for x in parts[1:]]
            except ValueError:
                log(f"[warn] {p.name}:{ln} 多边形坐标无法解析，跳过")
                continue
            xs, ys = xy[0::2], xy[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            boxes.append((c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        else:
            log(f"[warn] {p.name}:{ln} 字段数 {len(parts)} 既不是框也不是多边形，跳过")
    return boxes


def write_yolo_label(path, boxes) -> None:
    lines = []
    for c, cx, cy, w, h in boxes:
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def image_size(path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def count_classes(boxes) -> tuple[int, int]:
    n_drone = sum(1 for b in boxes if b[0] == CLS_TO_ID["drone"])
    n_bird = sum(1 for b in boxes if b[0] == CLS_TO_ID["bird"])
    return n_drone, n_bird


def default_source_from_path(path: Path) -> str:
    """`data/raw/<source>/...` → `<source>`；取不到就用父目录名。"""
    parts = [p for p in Path(path).parts]
    if "raw" in parts:
        i = parts.index("raw")
        if i + 1 < len(parts):
            return parts[i + 1]
    return Path(path).parent.name or "unknown"


_SAFE = __import__("re").compile(r"[^0-9A-Za-z._-]+")


def sanitize_stem(s: str) -> str:
    """把文件名里的空格、括号等换成下划线。

    Ultralytics 读 .txt 清单时按空白切分，文件名带空格会被切成两截、
    导致「图片找不到」。转换阶段统一清洗掉。
    """
    out = _SAFE.sub("_", str(s)).strip("_")
    return out or "img"

