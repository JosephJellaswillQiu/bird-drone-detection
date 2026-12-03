# -*- coding: utf-8 -*-
"""合成数据全链路自测：转换 → 去重 → 划分 → 统计 → 纯鸟子集 → copy-paste → FAR。

不依赖 torch / ultralytics / matplotlib，本地就能跑：
  python tests/smoke_test.py
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "src"))

import convert_to_yolo  # noqa: E402
import dedup_and_split  # noqa: E402
import data_stats  # noqa: E402
import make_birdonly  # noqa: E402
import copypaste_small  # noqa: E402
import oversample_birds  # noqa: E402
import eval_far  # noqa: E402
from _common import read_csv  # noqa: E402

WORK = ROOT / "tests" / "_smoke"
FAILS = []
SIZES = {"coco": (320, 240), "voc": (480, 360), "yolo": (400, 300)}


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


def draw_scene(path, w, h, kind, seed):
    """画一张有真实纹理的「天空 + 目标」图，保证不同图之间 pHash 差异足够大。"""
    rng = np.random.default_rng(seed)
    prng = random.Random(seed)

    base = np.zeros((h, w, 3), dtype=np.float32)
    c1 = np.array([prng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    c2 = np.array([prng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    ramp = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    base += c1[None, None, :] * (1 - ramp) + c2[None, None, :] * ramp

    for _ in range(prng.randint(0, 4)):  # 随机云块，制造结构差异
        x0, y0 = prng.randint(0, w - 1), prng.randint(0, h - 1)
        bw, bh = prng.randint(10, w // 2), prng.randint(6, h // 3)
        col = np.array([prng.randint(180, 255) for _ in range(3)], dtype=np.float32)
        base[max(0, y0):min(h, y0 + bh), max(0, x0):min(w, x0 + bw)] = col
    base += rng.normal(0, 6, base.shape)  # 纹理噪声
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)

    boxes = []
    if kind in ("drone", "mixed"):
        for _ in range(prng.randint(1, 2)):
            cx, cy = prng.randint(w // 6, w // 2), prng.randint(h // 6, h // 2)
            s = prng.randint(16, 34)
            d.rectangle([cx - s, cy - s // 3, cx + s, cy + s // 3], fill=(40, 40, 45))
            d.ellipse([cx - s, cy - s, cx + s, cy + s], outline=(20, 20, 25), width=2)
            boxes.append((0, cx - s, cy - s, cx + s, cy + s))
    if kind in ("bird", "mixed"):
        for _ in range(prng.randint(1, 2)):
            cx = prng.randint(w // 2, w - 30)
            cy = prng.randint(h // 3, h - 30)
            s = prng.randint(9, 20)
            d.line([(cx - s, cy), (cx, cy - s // 2), (cx + s, cy)], fill=(30, 30, 30), width=3)
            boxes.append((1, cx - s, cy - s, cx + s, cy + s))
    img.save(path)
    return boxes


def build_sources():
    raw = WORK / "data" / "raw"
    for sub in ("coco_set/images", "voc_set/JPEGImages", "voc_set/Annotations",
                "yolo_set/images", "yolo_set/labels"):
        (raw / sub).mkdir(parents=True, exist_ok=True)

    coco_imgs, coco_anns, ann_id = [], [], 1
    kinds = ["drone", "drone", "bird", "mixed", "empty"] * 4
    w, h = SIZES["coco"]
    for i, kind in enumerate(kinds):
        seq = f"seq{(i % 5) + 1:02d}"
        name = f"{seq}_{i:04d}.jpg"
        p = raw / "coco_set" / "images" / name
        boxes = draw_scene(p, w, h, kind, seed=i)
        coco_imgs.append({"id": i + 1, "file_name": name, "width": w, "height": h})
        for cls, x1, y1, x2, y2 in boxes:
            coco_anns.append({"id": ann_id, "image_id": i + 1,
                              "category_id": 1 if cls == 0 else 2,
                              "bbox": [x1, y1, x2 - x1, y2 - y1]})
            ann_id += 1
    (raw / "coco_set" / "annotations.json").write_text(json.dumps({
        "images": coco_imgs, "annotations": coco_anns,
        "categories": [{"id": 1, "name": "drone"}, {"id": 2, "name": "bird"}],
    }), encoding="utf-8")

    w, h = SIZES["voc"]
    voc_names = ["voc_0001.jpg", "voc_0002.jpg", "voc_0003.jpg", "voc_0004.jpg"]
    for i, name in enumerate(voc_names):
        p = raw / "voc_set" / "JPEGImages" / name
        boxes = draw_scene(p, w, h, ["bird", "mixed", "bird", "empty"][i], seed=100 + i)
        objs = "".join(
            f"<object><name>{'drone' if c == 0 else 'bird'}</name>"
            f"<bndbox><xmin>{int(x1)}</xmin><ymin>{int(y1)}</ymin>"
            f"<xmax>{int(x2)}</xmax><ymax>{int(y2)}</ymax></bndbox></object>"
            for c, x1, y1, x2, y2 in boxes)
        (raw / "voc_set" / "Annotations" / name.replace(".jpg", ".xml")).write_text(
            f"<annotation><filename>{name}</filename>"
            f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>",
            encoding="utf-8")

    # YOLO 源：原始类别顺序是 bird,drone，用来验证类别重映射
    w, h = SIZES["yolo"]
    for i in range(8):
        seq = f"orig{i % 3:02d}"
        name = f"{seq}_{i:04d}.jpg"
        p = raw / "yolo_set" / "images" / name
        boxes = draw_scene(p, w, h, ["bird", "mixed", "drone"][i % 3], seed=200 + i)
        lines = []
        for c, x1, y1, x2, y2 in boxes:
            src_cls = 0 if c == 1 else 1  # bird→0, drone→1
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            lines.append(f"{src_cls} {cx:.6f} {cy:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        (raw / "yolo_set" / "labels" / name.replace(".jpg", ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8")

    # 3 张近似重复：复制 coco 前 3 张并加轻微噪声
    dup_dir = raw / "dup_set" / "images"
    dup_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    dup_imgs, dup_anns, dup_id = [], [], 1
    for k, p in enumerate(sorted((raw / "coco_set" / "images").glob("*.jpg"))[:3]):
        arr = np.asarray(Image.open(p).convert("RGB")).astype(np.int16)
        noise = rng.integers(-4, 5, arr.shape)
        Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8)).save(dup_dir / p.name)
        dup_imgs.append({"id": k + 1, "file_name": p.name, "width": 320, "height": 240})
        src_id = next(im["id"] for im in coco_imgs if im["file_name"] == p.name)
        for a in coco_anns:
            if a["image_id"] == src_id:
                dup_anns.append({"id": dup_id, "image_id": k + 1,
                                 "category_id": a["category_id"], "bbox": a["bbox"]})
                dup_id += 1
    (raw / "dup_set" / "annotations.json").write_text(json.dumps({
        "images": dup_imgs, "annotations": dup_anns,
        "categories": [{"id": 1, "name": "drone"}, {"id": 2, "name": "bird"}],
    }), encoding="utf-8")

    return len(kinds) + len(voc_names) + 8 + 3


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    data_root = WORK / "data"

    print("== 1. 造合成数据")
    n_expected = build_sources()
    print(f"  生成 {n_expected} 张")

    print("== 2. 四种来源格式转换")
    rc = convert_to_yolo.main([
        "--src-format", "coco", "--src", "coco_set",
        "--images", str(data_root / "raw" / "coco_set" / "images"),
        "--ann", str(data_root / "raw" / "coco_set" / "annotations.json"),
        "--out", str(data_root / "stage" / "coco"), "--mode", "copy",
        "--seq-regex", r"^(?P<seq>seq\d+)_\d+$",
    ])
    check(rc == 0, "COCO 转换返回 0")
    rc = convert_to_yolo.main([
        "--src-format", "voc", "--src", "voc_set",
        "--images", str(data_root / "raw" / "voc_set" / "JPEGImages"),
        "--ann", str(data_root / "raw" / "voc_set" / "Annotations"),
        "--out", str(data_root / "stage" / "voc"), "--mode", "copy",
    ])
    check(rc == 0, "VOC 转换返回 0")
    rc = convert_to_yolo.main([
        "--src-format", "yolo", "--src", "yolo_set",
        "--images", str(data_root / "raw" / "yolo_set" / "images"),
        "--labels", str(data_root / "raw" / "yolo_set" / "labels"),
        "--src-names", "bird,drone",
        "--out", str(data_root / "stage" / "yolosrc"), "--mode", "copy",
        "--seq-regex", r"^(?P<seq>orig\d+)_\d+$",
    ])
    check(rc == 0, "YOLO 转换返回 0")
    rc = convert_to_yolo.main([
        "--src-format", "coco", "--src", "dup_set",
        "--images", str(data_root / "raw" / "dup_set" / "images"),
        "--ann", str(data_root / "raw" / "dup_set" / "annotations.json"),
        "--out", str(data_root / "stage" / "dup"), "--mode", "copy",
        "--source-name", "dup_set",
    ])
    check(rc == 0, "重复集转换返回 0")

    rows = read_csv(data_root / "stage" / "coco" / "index.csv")
    check(len(rows) == 20, f"COCO 阶段产出 20 行（实际 {len(rows)}）")
    check(len({r["seq"] for r in rows}) == 5, "COCO 抽出 5 个序列")
    yrows = read_csv(data_root / "stage" / "yolosrc" / "index.csv")
    check(sum(int(r["n_bird"]) for r in yrows) > 0, "YOLO 源类别重映射后仍有 bird 框")
    check(sum(int(r["n_drone"]) for r in yrows) > 0, "YOLO 源类别重映射后仍有 drone 框")

    print("== 3. 去重 + 按序列划分")
    rc = dedup_and_split.main([
        "--data-root", str(data_root),
        "--stages", str(data_root / "stage" / "coco"),
        str(data_root / "stage" / "voc"),
        str(data_root / "stage" / "yolosrc"),
        str(data_root / "stage" / "dup"),
        "--dedup-threshold", "4", "--seed", "0",
    ])
    check(rc == 0, "去重划分返回 0")
    report = json.loads((data_root / "processed" / "report.json").read_text(encoding="utf-8"))
    check(3 <= report["n_removed"] <= 5,
          f"只删掉造的 3 张重复（实际删 {report['n_removed']}，没误杀）")
    meta = read_csv(data_root / "processed" / "meta.csv")
    check(len(meta) == report["n_keep"], "meta.csv 行数与报告一致")

    by_seq = {}
    for m in meta:
        by_seq.setdefault(m["seq"], set()).add(m["split"])
    leaked = {s: v for s, v in by_seq.items() if len(v) > 1}
    check(not leaked, f"没有序列跨划分泄漏（违规 {list(leaked)[:3]}）")
    check(sum(1 for m in meta if m["split"] == "test") > 0, "test 划分非空")
    y = (data_root / "processed" / "data.yaml").read_text(encoding="utf-8")
    check("names:" in y and "drone" in y and "bird" in y, "data.yaml 含类别名")
    check(Path(y.split("path:")[1].splitlines()[0].strip()).exists(), "data.yaml 的 path 指向真实目录")

    print("== 4. 统计")
    rc = data_stats.main(["--data-root", str(data_root)])
    check(rc == 0, "统计返回 0")
    stats = json.loads((data_root / "processed" / "stats" / "stats.json").read_text(encoding="utf-8"))
    check(stats["totals"]["boxes"] > 0, "统计到框数")
    check("box_area_quantiles" in stats and stats["box_area_quantiles"]["bird"]["n"] > 0,
          "鸟类框尺度统计有值")

    print("== 5. 纯鸟子集")
    rc = make_birdonly.main(["--data-root", str(data_root)])
    check(rc == 0, "纯鸟子集返回 0")
    bo = (data_root / "processed" / "splits" / "birdonly.txt").read_text(encoding="utf-8").split()
    check(len(bo) > 0, f"纯鸟子集非空（{len(bo)} 张）")
    bo_meta = [m for m in meta if m["image"] in set(bo)]
    check(all(int(m["n_drone"]) == 0 for m in bo_meta), "纯鸟子集内没有 drone 框")
    check(all(int(m["n_bird"]) > 0 for m in bo_meta), "纯鸟子集内确实有鸟")

    print("== 6. 过采样（E1）")
    rc = oversample_birds.main(["--data-root", str(data_root), "--factor", "2"])
    check(rc == 0, "过采样返回 0")
    ov = json.loads((data_root / "processed" / "oversample_report.json").read_text(encoding="utf-8"))
    check(ov["list_len"] == ov["train_images"] + ov["train_with_bird"] * 2,
          f"清单行数 = 原图 + 含鸟图×2（{ov['list_len']}）")
    check((data_root / "processed" / "data_e1.yaml").exists(), "生成 data_e1.yaml")

    print("== 7. copy-paste 合成（E2）")
    rc = copypaste_small.main(["--data-root", str(data_root), "--per-image", "2", "--seed", "0"])
    check(rc == 0, "copy-paste 返回 0")
    cp = json.loads((data_root / "processed" / "copypaste_report.json").read_text(encoding="utf-8"))
    check(cp["aug_images"] > 0, f"合成了 {cp['aug_images']} 张图")
    check(cp["pasted_instances"] > 0, f"粘贴鸟 {cp['pasted_instances']} 次")
    e2 = data_root / "processed" / "data_e2.yaml"
    check(e2.exists() and "train_e2.txt" in e2.read_text(encoding="utf-8"),
          "data_e2.yaml 指向 train_e2")
    aug_label = next((data_root / "aug" / "copypaste" / "labels").glob("*.txt"))
    n_lines = len([ln for ln in aug_label.read_text(encoding="utf-8").splitlines() if ln.strip()])
    check(n_lines >= 2, f"合成标签含原有框 + 新粘贴的鸟（{n_lines} 行）")

    print("== 8. FAR 计算（伪造预测：2 张高分虚警 + 1 张低分虚警）")
    n = len(bo)
    preds_path = WORK / "fake_preds.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for i, key in enumerate(bo):
            dets = []
            if i < 2:
                dets.append({"cls": 0, "conf": 0.90})
            elif i == 2:
                dets.append({"cls": 0, "conf": 0.40})
            dets.append({"cls": 1, "conf": 0.80})
            f.write(json.dumps({"image": key, "detections": dets}) + "\n")

    out_dir = WORK / "results"
    rc = eval_far.main(["--data-root", str(data_root), "--preds", str(preds_path),
                        "--name", "fake", "--out", str(out_dir)])
    check(rc == 0, "FAR 评测返回 0")
    summ = json.loads((out_dir / "fake_summary.json").read_text(encoding="utf-8"))
    far50 = next(r["far"] for r in summ["curve"] if abs(r["threshold"] - 0.5) < 1e-6)
    check(abs(far50 - 2 / n) < 1e-9, f"FAR@0.5 = {far50:.4f}，期望 {2/n:.4f}")
    far30 = next(r["far"] for r in summ["curve"] if abs(r["threshold"] - 0.3) < 1e-6)
    check(abs(far30 - 3 / n) < 1e-9, f"FAR@0.3 = {far30:.4f}（低分虚警被计入）")
    check(summ["n_images"] == n, "FAR 统计的图像数正确")

    rows_curve = summ["curve"]
    # FAR 只有三档：t<=0.4 → 0.333；0.4<t<=0.9 → 0.222；t>0.9 → 0
    # 目标 0.25 时，满足条件的是一整个上区间，正确解是下沿 0.45 而不是 0.95
    op25 = eval_far.operating_point(rows_curve, 0.25)
    check(op25 is not None and abs(op25["threshold"] - 0.45) < 1e-6,
          f"工作点取满足 FAR 的最低阈值（得到 {op25['threshold'] if op25 else None}，期望 0.45）")
    check(op25 is not None and abs(op25["far"] - 2 / n) < 1e-9,
          f"该工作点的 FAR = {op25['far']:.4f}，期望 {2/n:.4f}")
    op0 = eval_far.operating_point(rows_curve, 1.01)
    check(op0 is not None and abs(op0["threshold"] - 0.05) < 1e-6,
          "目标极宽松时退到最低阈值 0.05")
    check(eval_far.operating_point(rows_curve, -0.1) is None,
          "目标不可能达到时返回 None 而不是乱给一个点")

    print()
    if FAILS:
        print(f"!! {len(FAILS)} 项未通过：")
        for m in FAILS:
            print("   -", m)
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
