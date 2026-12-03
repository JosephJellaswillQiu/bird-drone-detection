# -*- coding: utf-8 -*-
"""把第三方数据集统一转成 YOLO 目录 + index.csv。

支持三种来源格式：

  COCO json :  python tools/convert_to_yolo.py --src-format coco \
                 --src data/raw/birdddrone --images data/raw/birdddrone/images \
                 --ann data/raw/birdddrone/annotations.json --out data/stage/birddrone

  Pascal VOC: python tools/convert_to_yolo.py --src-format voc \
                 --src data/raw/avss2021 --images data/raw/avss2021/JPEGImages \
                 --ann data/raw/avss2021/Annotations --out data/stage/avss2021

  已是 YOLO : python tools/convert_to_yolo.py --src-format yolo \
                 --src data/raw/roboflow --images data/raw/roboflow/images \
                 --labels data/raw/roboflow/labels --src-names bird,drone \
                 --out data/stage/roboflow

产物：
  <out>/images/*.jpg|png
  <out>/labels/*.txt
  <out>/index.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    CLASSES, CLS_TO_ID, INDEX_FIELDS, count_classes, default_source_from_path,
    ensure_dir, image_size, log, read_yolo_label, rel_posix, sanitize_stem,
    write_csv, write_yolo_label,
)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_class_map(text: str | None) -> dict[str, str]:
    """`--class-map drone_=drone,bird_=bird` → dict。未给出时用内置同义词。"""
    mapping = {
        "drone": "drone", "uav": "drone", "quadcopter": "drone",
        "bird": "bird", "birds": "bird",
    }
    if not text:
        return mapping
    for pair in text.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" in pair:
            src, dst = pair.split(":", 1)
        elif "=" in pair:
            src, dst = pair.split("=", 1)
        else:
            raise SystemExit(f"--class-map 格式应为 src:dst，收到 {pair!r}")
        mapping[src.strip().lower()] = dst.strip().lower()
    return mapping


def map_class(name: str, class_map: dict[str, str]) -> int | None:
    target = class_map.get(str(name).strip().lower())
    if target is None:
        return None
    return CLS_TO_ID.get(target)


def derive_seq(filename: str, parent: str, regex: str | None) -> str:
    """序列键。给了正则就用正则，否则退化为父目录名。"""
    if regex:
        m = re.match(regex, filename)
        if m:
            return m.group("seq") if "seq" in (m.groupdict() or {}) else m.group(0)
    return parent or "default"


def parse_prefix_map(text: str | None) -> list[tuple[str, int]]:
    """`B:bird,D:drone` → [("B", 1), ("D", 0)]，长前缀优先匹配。"""
    if not text:
        return []
    out = []
    for pair in text.split(","):
        pair = pair.strip()
        if not pair:
            continue
        sep = ":" if ":" in pair else "="
        if sep not in pair:
            raise SystemExit(f"--class-from-prefix 格式应为 前缀:类别，收到 {pair!r}")
        pref, cls_name = pair.split(sep, 1)
        cls = CLS_TO_ID.get(cls_name.strip().lower())
        if cls is None:
            raise SystemExit(f"未知类别 {cls_name!r}，只能是 {list(CLS_TO_ID)}")
        out.append((pref.strip().upper(), cls))
    out.sort(key=lambda x: -len(x[0]))
    return out


def prefix_class(filename: str, pmap: list[tuple[str, int]]) -> int | None:
    up = Path(filename).name.upper()
    for pref, cls in pmap:
        if up.startswith(pref):
            return cls
    return None


def place_image(src: Path, dst: Path, mode: str) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        return
    if mode == "symlink":
        os.symlink(src, dst)
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def convert_coco(args, class_map) -> list[dict]:
    ann = json.loads(Path(args.ann).read_text(encoding="utf-8"))
    cat_names = {c["id"]: c.get("name", str(c["id"])) for c in ann.get("categories", [])}
    img_dir = Path(args.images)
    out = ensure_dir(args.out)

    per_image: dict[int, list] = {}
    dropped = 0
    for a in ann.get("annotations", []):
        cname = cat_names.get(a.get("category_id"))
        cls = map_class(cname, class_map) if cname is not None else None
        if cls is None:
            dropped += 1
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            dropped += 1
            continue
        per_image.setdefault(a["image_id"], []).append((cls, x, y, w, h))

    rows = []
    for im in ann.get("images", []):
        src = img_dir / im["file_name"]
        if not src.exists():
            log(f"[warn] 图片缺失：{src}")
            continue
        W, H = im.get("width"), im.get("height")
        if not W or not H:
            W, H = image_size(src)
        boxes = []
        for cls, x, y, w, h in per_image.get(im["id"], []):
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            bw, bh = w / W, h / H
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                dropped += 1
                continue
            boxes.append((cls, min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0),
                          min(bw, 1.0), min(bh, 1.0)))
        rows.append(_emit(src, boxes, W, H, args, class_map))
    log(f"[coco] 图像 {len(rows)}，丢弃标注 {dropped}")
    return rows


def convert_voc(args, class_map) -> list[dict]:
    import xml.etree.ElementTree as ET

    img_dir, ann_dir = Path(args.images), Path(args.ann)
    rows, dropped = [], 0
    for xml in sorted(ann_dir.rglob("*.xml")):
        root = ET.parse(xml).getroot()
        fname = (root.findtext("filename") or xml.stem).strip()
        src = img_dir / fname
        if not src.exists():
            cand = list(img_dir.rglob(Path(fname).stem + ".*"))
            if not cand:
                log(f"[warn] 找不到图片：{fname}")
                continue
            src = cand[0]
        size = root.find("size")
        W = int(float(size.findtext("width"))) if size is not None else 0
        H = int(float(size.findtext("height"))) if size is not None else 0
        if not W or not H:
            W, H = image_size(src)
        boxes = []
        for obj in root.findall("object"):
            cls = map_class(obj.findtext("name"), class_map)
            if cls is None:
                dropped += 1
                continue
            bb = obj.find("bndbox")
            x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
            x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
            w, h = x2 - x1, y2 - y1
            if w <= 1 or h <= 1:
                dropped += 1
                continue
            boxes.append((cls, (x1 + w / 2) / W, (y1 + h / 2) / H, w / W, h / H))
        rows.append(_emit(src, boxes, W, H, args, class_map))
    log(f"[voc] 图像 {len(rows)}，丢弃标注 {dropped}")
    return rows


def convert_yolo(args, class_map) -> list[dict]:
    img_dir, lab_dir = Path(args.images), Path(args.labels)
    if not args.src_names:
        raise SystemExit("--src-format yolo 需要 --src-names，例如 --src-names bird,drone")
    src_names = [n.strip() for n in args.src_names.split(",") if n.strip()]
    pmap = getattr(args, "_pmap", None)
    rows, dropped, skipped_empty, no_prefix = [], 0, 0, 0
    for src in sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT):
        rel = src.relative_to(img_dir).with_suffix(".txt")
        lab = lab_dir / rel
        raw = read_yolo_label(lab) if lab.exists() else []

        if pmap:
            # 类别由文件名前缀决定，标签里的类别下标不可信（本项目用的 Bird vs Drone
            # 数据集就是全部写成 0，只有目录名区分鸟/机）
            forced = prefix_class(src.name, pmap)
            if forced is None:
                no_prefix += 1
                continue
            boxes = [(forced, cx, cy, w, h) for _, cx, cy, w, h in raw]
        else:
            boxes = []
            for cls, cx, cy, w, h in raw:
                if cls >= len(src_names):
                    dropped += 1
                    continue
                dst = map_class(src_names[cls], class_map)
                if dst is None:
                    dropped += 1
                    continue
                boxes.append((dst, cx, cy, w, h))

        if args.skip_empty and not boxes:
            skipped_empty += 1
            continue

        W, H = image_size(src)
        rows.append(_emit(src, boxes, W, H, args, class_map))

    log(f"[yolo] 图像 {len(rows)}，丢弃标注 {dropped}，"
        f"跳过空标注 {skipped_empty}，无法定类 {no_prefix}")
    return rows


def _emit(src: Path, boxes, W, H, args, class_map) -> dict:
    source = args.source_name or default_source_from_path(src)
    stem = f"{source}__{sanitize_stem(src.stem)}"
    out = Path(args.out)
    dst_img = out / "images" / (stem + src.suffix.lower())
    dst_lab = out / "labels" / (stem + ".txt")
    place_image(src, dst_img, args.mode)
    write_yolo_label(dst_lab, boxes)
    seq = derive_seq(src.stem, src.parent.name, args.seq_regex)
    n_drone, n_bird = count_classes(boxes)
    return {
        "stem": stem,
        "image": rel_posix(dst_img, out),
        "label": rel_posix(dst_lab, out),
        "source": source,
        "seq": f"{source}::{seq}",
        "n_drone": n_drone,
        "n_bird": n_bird,
        "width": W,
        "height": H,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="统一转换为 YOLO 目录 + index.csv")
    ap.add_argument("--src-format", required=True, choices=["coco", "voc", "yolo"])
    ap.add_argument("--src", required=True, help="原始数据集根目录（只用于推断 source 名）")
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", help="COCO json 或 VOC Annotations 目录")
    ap.add_argument("--labels", help="已是 YOLO 时的标签目录")
    ap.add_argument("--src-names", help="已是 YOLO 时的原始类别名，逗号分隔，按类别下标排列")
    ap.add_argument("--out", required=True)
    ap.add_argument("--class-map", help="类别名映射，如 bird_:bird,drone_:drone")
    ap.add_argument("--seq-regex", help="从文件名提取序列号的正则，需含 (?P<seq>...)")
    ap.add_argument("--source-name", help="覆盖 source 字段（默认取 raw/<name>）")
    ap.add_argument("--mode", default="hardlink", choices=["hardlink", "copy", "symlink"])
    ap.add_argument("--class-from-prefix",
                    help="忽略标签里的类别下标，按文件名前缀定类，如 B:bird,D:drone")
    ap.add_argument("--skip-empty", action="store_true",
                    help="丢掉没有标注的图（避免把漏标当背景）")
    args = ap.parse_args(argv)

    if args.mode == "symlink":
        log("[warn] symlink 模式在跨盘/打包上传时容易失效，服务器上建议 hardlink 或 copy")

    args._pmap = parse_prefix_map(args.class_from_prefix)
    class_map = parse_class_map(args.class_map)
    if args.src_format == "coco":
        if not args.ann:
            raise SystemExit("coco 格式需要 --ann")
        rows = convert_coco(args, class_map)
    elif args.src_format == "voc":
        if not args.ann:
            raise SystemExit("voc 格式需要 --ann")
        rows = convert_voc(args, class_map)
    else:
        if not (args.labels and args.src_names):
            raise SystemExit("yolo 格式需要 --labels 与 --src-names")
        rows = convert_yolo(args, class_map)

    if not rows:
        raise SystemExit("没有产出任何样本，检查路径与类别映射")

    rows.sort(key=lambda r: r["stem"])
    write_csv(Path(args.out) / "index.csv", rows, INDEX_FIELDS)

    n_drone = sum(int(r["n_drone"]) for r in rows)
    n_bird = sum(int(r["n_bird"]) for r in rows)
    n_seq = len({r["seq"] for r in rows})
    log(f"完成：{len(rows)} 张图，drone 框 {n_drone}，bird 框 {n_bird}，序列 {n_seq} 个")
    log(f"清单：{Path(args.out) / 'index.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
