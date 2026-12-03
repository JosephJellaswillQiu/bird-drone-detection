# -*- coding: utf-8 -*-
"""把所有 results/*.json 汇总成一张表，直接贴进报告。

    python tools/collect_results.py
    python tools/collect_results.py --md results/table.md --csv results/table.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import log, read_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# 实验编号 → 显示名（报告里用）
NICE = {
    "e0_bvbd": "E0 YOLOv8n",
    "e0bvbd": "E0 YOLOv8n",
    "e0": "E0 YOLOv8n",
    "e3_p2": "E3 +P2头",
    "e6_yolov8s": "E6 YOLOv8s",
    "e1_oversample": "E1 +过采样",
    "e5_img1024": "E5 输入1024",
    "e7_yolo11n": "E7 YOLO11n",
}


def base_of(name: str) -> str:
    for suf in ("_test", "_far", "_val"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--md", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args(argv)

    res_dir = ROOT / args.dir
    if not res_dir.exists():
        log(f"[ERROR] 没有 {res_dir}")
        return 1

    map_rows, far_rows = {}, {}
    for f in sorted(res_dir.glob("*.json")):
        try:
            d = read_json(f)
        except Exception:  # noqa: BLE001
            continue
        if "map50" in d:
            map_rows[base_of(d.get("name", f.stem))] = d
        elif "operating_point" in d:
            far_rows[base_of(d.get("name", f.stem))] = d

    keys = sorted(set(map_rows) | set(far_rows))
    if not keys:
        log("results/ 里还没有可汇总的结果")
        return 1

    header = ["实验", "mAP50", "mAP50-95", "P", "R", "AP_drone", "AP_bird", "FAR", "FAR@阈值", "n(纯鸟)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for k in keys:
        m = map_rows.get(k, {})
        far = far_rows.get(k, {})
        ap = m.get("ap_per_class", {}) or {}
        op = (far or {}).get("operating_point") or {}
        row = [
            NICE.get(k, k),
            f"{m['map50']:.4f}" if "map50" in m else "—",
            f"{m['map50_95']:.4f}" if "map50_95" in m else "—",
            f"{m['precision']:.3f}" if "precision" in m else "—",
            f"{m['recall']:.3f}" if "recall" in m else "—",
            f"{ap.get('drone', float('nan')):.3f}" if ap.get("drone") is not None else "—",
            f"{ap.get('bird', float('nan')):.3f}" if ap.get("bird") is not None else "—",
            f"{op['far']*100:.2f}%" if op else "—",
            f"{op['threshold']:.2f}" if op else "—",
            str(far.get("n_images", "—")) if far else "—",
        ]
        lines.append("| " + " | ".join(row) + " |")

    md = "\n".join(lines)
    print(md)

    if args.md:
        (ROOT / args.md).write_text(md + "\n", encoding="utf-8")
        log(f"→ {ROOT / args.md}")
    if args.csv:
        import csv
        with open(ROOT / args.csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for ln in lines[2:]:
                w.writerow([c.strip() for c in ln.strip("|").split("|")])
        log(f"→ {ROOT / args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
