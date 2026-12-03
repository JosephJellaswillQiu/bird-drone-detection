# -*- coding: utf-8 -*-
"""从测试集里挖失败案例，供报告 6.4 使用。

分三类，各取若干个最典型样本，把 GT（绿）与预测（红）画在同一张图上：
  A. 纯鸟图上的无人机虚警 —— 业务上最不能接受的一类
  B. 漏检最多的图        —— 按漏掉的 GT 数排序
  C. 小目标漏检          —— 只统计边长 < 32px 的 GT 是否被检出

    python src/find_failures.py --weights runs/e0_bvbd/weights/best.pt --top 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from _common import log, read_yolo_label, write_json  # noqa: E402

NAMES = {0: "drone", 1: "bird"}
COLOR_GT = (0, 200, 0)
COLOR_PRED = (220, 40, 40)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def draw(img_path: Path, gts, preds, out_path: Path, title: str):
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)

    def px(b):
        return [b[0] * W, b[1] * H, b[2] * W, b[3] * H]

    for cls, x1, y1, x2, y2 in gts:
        d.rectangle(px((x1, y1, x2, y2)), outline=COLOR_GT, width=3)
        d.text((px((x1, y1, x2, y2))[0] + 3, px((x1, y1, x2, y2))[1] + 2),
               f"GT {NAMES.get(cls, cls)}", fill=COLOR_GT)
    for cls, conf, x1, y1, x2, y2 in preds:
        d.rectangle(px((x1, y1, x2, y2)), outline=COLOR_PRED, width=2)
        d.text((px((x1, y1, x2, y2))[0] + 3, px((x1, y1, x2, y2))[3] - 12),
               f"{NAMES.get(cls, cls)} {conf:.2f}", fill=COLOR_PRED)
    d.text((6, 6), title, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="挖掘测试集失败案例")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="1")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", default="results/failures")
    ap.add_argument("--report", default="results/failures.json")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    data_root = Path(args.data_root).resolve() if not Path(args.data_root).is_absolute() \
        else Path(args.data_root)
    list_path = data_root / "processed" / "splits" / f"{args.split}.txt"
    keys = [ln.strip() for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    log(f"[load] {args.split} {len(keys)} 张")

    out_dir = ROOT / args.out
    model = YOLO(str(args.weights))
    srcs = [str(data_root / k) if not Path(k).is_absolute() else k for k in keys]

    cases = {"false_alarm": [], "missed": [], "small_missed": []}
    small_total = small_hit = 0

    results = model.predict(srcs, imgsz=args.imgsz, conf=0.001, iou=0.7,
                            device=args.device, stream=True, verbose=False, half=True)
    for key, src, r in zip(keys, srcs, results):
        p = Path(src)
        lab = data_root / "processed" / key
        lab = lab.parent.parent / "labels" / (Path(key).stem + ".txt") if key.endswith(".txt") else None
        # 标签在图片同级 labels/ 下
        lab = Path(src).parent.parent / "labels" / (Path(src).stem + ".txt")
        gts = []
        if lab.exists():
            for c, cx, cy, w, h in read_yolo_label(lab):
                gts.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

        preds = []
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes:
                conf = float(b.conf[0])
                if conf < args.conf:
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                W, H = r.orig_shape[1], r.orig_shape[0]
                preds.append((int(b.cls[0]), conf, x1 / W, y1 / H, x2 / W, y2 / H))

        # A. 纯鸟图上的 drone 虚警
        only_bird = gts and all(g[0] == 1 for g in gts)
        fa = [pd for pd in preds if pd[0] == 0]
        if only_bird and fa:
            cases["false_alarm"].append({
                "image": key, "n_fa": len(fa),
                "max_conf": max(p[1] for p in fa),
                "gts": gts, "preds": preds,
            })

        # B. 漏检
        matched = set()
        for g in gts:
            best, bi = 0.0, None
            for i, pd in enumerate(preds):
                if pd[0] != g[0]:
                    continue
                v = iou(g[1:], pd[2:])
                if v > best:
                    best, bi = v, i
            if best >= args.iou and bi is not None:
                matched.add(bi)
        n_missed = len(gts) - len(matched)
        if gts and n_missed > 0:
            cases["missed"].append({
                "image": key, "n_gt": len(gts), "n_missed": n_missed,
                "gts": gts, "preds": preds,
            })

        # C. 小目标
        for g in gts:
            side = (g[3] - g[1]) * 640
            if side < 32:
                small_total += 1
                hit = any(iou(g[1:], pd[2:]) >= args.iou and pd[0] == g[0] for pd in preds)
                small_hit += int(hit)
                if not hit:
                    cases["small_missed"].append({
                        "image": key, "side_px": round(side, 1),
                        "cls": NAMES.get(g[0], g[0]), "gts": gts, "preds": preds,
                    })

    # 排序并保存图
    cases["false_alarm"].sort(key=lambda c: -c["max_conf"])
    cases["missed"].sort(key=lambda c: -c["n_missed"])
    summary = {}
    for kind, items in cases.items():
        picked = items[: args.top]
        for i, c in enumerate(picked):
            src = data_root / c["image"] if not Path(c["image"]).is_absolute() else Path(c["image"])
            if not src.exists():
                src = Path(c["image"])
            title = f"{kind} #{i+1}"
            try:
                draw(src, c["gts"], c["preds"], out_dir / f"{kind}_{i+1}.jpg", title)
            except Exception as e:  # noqa: BLE001
                log(f"[warn] 画图失败 {src}: {e}")
            c.pop("gts", None)
            c.pop("preds", None)
        summary[kind] = {"n_cases": len(items), "examples": picked}
        log(f"[{kind}] 命中 {len(items)} 例，已导出 {len(picked)} 张到 {out_dir}")

    summary["small_target_recall"] = {
        "gt_lt32px": small_total,
        "hit": small_hit,
        "recall": round(small_hit / small_total, 4) if small_total else None,
    }
    log(f"[小目标] <32px 的 GT {small_total} 个，检出 {small_hit} 个，"
        f"召回 {summary['small_target_recall']['recall']}")

    write_json(ROOT / args.report, summary)
    log(f"→ {ROOT / args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
