# -*- coding: utf-8 -*-
"""跑 Ultralytics 的 val，把 mAP / 分类别 AP / 速度导成 JSON。

  python src/eval_map.py --weights runs/e0_baseline/weights/best.pt \
      --data data/processed/data.yaml --split test --name e0_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from _common import log, write_json  # noqa: E402


def _get(obj, names, default=None):
    for n in names:
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="mAP 评测")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/processed/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True,
                    help="关闭可避免在受限网络下卡在绘图/字体下载：--no-plots")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        log("[ERROR] 没有 ultralytics")
        return 2

    model = YOLO(str(args.weights))
    m = model.val(
        data=str(ROOT / args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        plots=args.plots,
        verbose=False,
    )
    box = m.box
    # 注意：box.maps 是 numpy 数组，不能写成 `getattr(...) or []`，
    # 那样会触发数组的真值判断而抛 ValueError。
    maps_arr = getattr(box, "maps", None)
    maps = list(maps_arr) if maps_arr is not None else []
    names = getattr(m, "names", {0: "drone", 1: "bird"})
    if isinstance(names, list):
        names = dict(enumerate(names))

    rec = {
        "name": args.name,
        "weights": str(args.weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "map50_95": float(_get(box, ["map"], 0.0)),
        "map50": float(_get(box, ["map50"], 0.0)),
        "map75": float(_get(box, ["map75"], 0.0)),
        "precision": float(_get(box, ["mp"], 0.0)),
        "recall": float(_get(box, ["mr"], 0.0)),
        "ap_per_class": {str(names.get(i, i)): float(v) for i, v in enumerate(maps)},
        "speed_ms": {k: float(v) for k, v in (getattr(m, "speed", {}) or {}).items()},
        "nc": int(getattr(box, "nc", len(names))),
    }
    out_dir = ROOT / args.out
    write_json(out_dir / f"{args.name}.json", rec)
    log(json.dumps({k: rec[k] for k in ("map50", "map50_95", "ap_per_class", "speed_ms")},
                   ensure_ascii=False, indent=2))
    log(f"→ {out_dir / (args.name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
