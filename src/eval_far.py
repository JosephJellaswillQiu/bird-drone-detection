# -*- coding: utf-8 -*-
"""虚警率 FAR 评测（本题的第二层指标）。

在「纯鸟子集」上跑推理：只要某张图里出现了 conf >= t 的 drone 检测，
就算一次虚警。FAR(t) = 虚警图像数 / 纯鸟图像总数。

两种输入方式：
  # 1) 直接给权重，现场推理
  python src/eval_far.py --weights runs/e4/weights/best.pt --list data/processed/splits/birdonly.txt --name e4_far

  # 2) 读离线预测（没有 GPU 也能算，方便复算和自测）
  python src/eval_far.py --preds preds/birdonly.jsonl --list ... --name e4_far
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from _common import ensure_dir, log, write_json  # noqa: E402

DRONE = 0
BIRD = 1


def load_keys(path: Path, data_root: Path) -> list[str]:
    keys = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not keys:
        raise SystemExit(f"{path} 是空的")
    return keys


def preds_from_jsonl(path: Path) -> dict[str, list[dict]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[rec["image"]] = rec.get("detections", [])
    return out


def preds_from_model(weights, keys, data_root, imgsz=640, device="0", conf=0.001, half=None):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out: dict[str, list[dict]] = {}
    srcs = [str(data_root / k) for k in keys]
    log(f"[infer] {len(srcs)} 张，imgsz={imgsz} device={device}")
    if half is None:
        half = str(device) != "cpu"   # CPU 上 half 会直接报错
    results = model.predict(srcs, imgsz=imgsz, conf=conf, iou=0.7, device=device,
                            stream=True, verbose=False, half=half, batch=1)
    for key, r in zip(keys, results):
        dets = []
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes):
            cls = boxes.cls.cpu().numpy().astype(int).tolist()
            cf = boxes.conf.cpu().numpy().tolist()
            dets = [{"cls": c, "conf": float(p)} for c, p in zip(cls, cf)]
        out[key] = dets
    return out


def sweep(preds, keys, thresholds):
    rows = []
    for t in thresholds:
        n_fa = n_bird_hit = 0
        n_drone_det = 0
        for k in keys:
            dets = preds.get(k, [])
            if any(d["cls"] == DRONE and d["conf"] >= t for d in dets):
                n_fa += 1
            if any(d["cls"] == BIRD and d["conf"] >= t for d in dets):
                n_bird_hit += 1
            n_drone_det += sum(1 for d in dets if d["cls"] == DRONE and d["conf"] >= t)
        n = len(keys)
        rows.append({
            "threshold": float(t),
            "far": n_fa / n,
            "false_alarm_images": n_fa,
            "bird_detect_rate": n_bird_hit / n,
            "drone_dets_per_image": n_drone_det / n,
            "far_ci95": float(1.96 * np.sqrt(max(n_fa / n * (1 - n_fa / n), 1e-9) / n)),
        })
    return rows


def operating_point(rows, target):
    """FAR 随阈值升高单调下降，所以满足 FAR<=target 的是一段上区间。

    要拿的是区间下沿——阈值最低、检出率最高的那个点，不是最高阈值。
    """
    ok = [r for r in rows if r["far"] <= target]
    if not ok:
        return None
    return min(ok, key=lambda r: r["threshold"])


def plot(rows, out_png: Path):
    from _plot import setup_cjk
    setup_cjk()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        log(f"[warn] 跳过绘图：{e}")
        return
    t = [r["threshold"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax1.plot(t, [r["far"] * 100 for r in rows], "o-", color="#c0504d", label="FAR")
    ax1.set_xlabel("置信度阈值")
    ax1.set_ylabel("虚警率 FAR (%)", color="#c0504d")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(t, [r["bird_detect_rate"] * 100 for r in rows], "s--", color="#3b6fb6", label="鸟检出率")
    ax2.set_ylabel("鸟检出率 (%)", color="#3b6fb6")
    fig.suptitle("虚警率 / 鸟检出率 随阈值变化")
    fig.tight_layout()
    ensure_dir(out_png.parent)
    fig.savefig(out_png)
    log(f"[plot] {out_png}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="虚警率 FAR 评测")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--list", default=None, help="纯鸟子集清单，默认 processed/splits/birdonly.txt")
    ap.add_argument("--preds", default=None, help="离线预测 jsonl")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--target-far", type=float, default=0.05)
    ap.add_argument("--thr", nargs=3, type=float, default=[0.05, 0.95, 0.05])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    list_path = Path(args.list) if args.list else data_root / "processed" / "splits" / "birdonly.txt"
    if not list_path.exists():
        raise SystemExit(f"找不到 {list_path}，先跑 tools/make_birdonly.py")
    keys = load_keys(list_path, data_root)

    if args.preds:
        preds = preds_from_jsonl(Path(args.preds))
    elif args.weights:
        preds = preds_from_model(args.weights, keys, data_root, args.imgsz, args.device)
    else:
        raise SystemExit("需要 --preds 或 --weights")

    missing = [k for k in keys if k not in preds]
    if missing:
        log(f"[warn] {len(missing)} 张图没有预测记录，按「无检测」计")
        for k in missing:
            preds[k] = []

    thresholds = np.round(np.arange(args.thr[0], args.thr[1] + 1e-9, args.thr[2]), 4)
    rows = sweep(preds, keys, thresholds)

    out_dir = ROOT / args.out
    ensure_dir(out_dir)
    import csv
    with open(out_dir / f"{args.name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    op = operating_point(rows, args.target_far)
    summary = {
        "name": args.name,
        "n_images": len(keys),
        "target_far": args.target_far,
        "operating_point": op,
        "far_at_0p25": next((r["far"] for r in rows if abs(r["threshold"] - 0.25) < 1e-6), None),
        "curve": rows,
    }
    write_json(out_dir / f"{args.name}_summary.json", summary)

    log(f"纯鸟图 {len(keys)} 张")
    if op:
        log(f"工作点：阈值 {op['threshold']:.2f} → FAR {op['far']:.2%}（±{op['far_ci95']:.2%}），"
            f"鸟检出率 {op['bird_detect_rate']:.2%}")
    else:
        log(f"[warn] 没有阈值能把 FAR 压到 {args.target_far:.0%} 以下")
    if args.plot:
        plot(rows, out_dir / f"{args.name}_curve.png")
    log(f"→ {out_dir / (args.name + '.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
