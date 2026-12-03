# -*- coding: utf-8 -*-
"""抽出「纯鸟子集」——只含鸟、不含无人机的图像，用来算虚警率 FAR。

  python tools/make_birdonly.py --data-root data
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import log, read_csv, write_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构造纯鸟子集（FAR 评测用）")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--meta", default=None)
    ap.add_argument("--split", default="test", help="从哪个划分里抽，默认 test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    meta_path = Path(args.meta) if args.meta else data_root / "processed" / "meta.csv"
    out_dir = Path(args.out) if args.out else data_root / "processed"
    if not meta_path.exists():
        raise SystemExit(f"找不到 {meta_path}")

    meta = read_csv(meta_path)
    picked = [
        m for m in meta
        if m["split"] == args.split and int(m["n_drone"]) == 0 and int(m["n_bird"]) > 0
    ]
    if not picked:
        log(f"[warn] {args.split} 里没有纯鸟图，退回全库检索")
        picked = [m for m in meta if int(m["n_drone"]) == 0 and int(m["n_bird"]) > 0]

    lines = sorted(m["image"] for m in picked)
    (out_dir / "splits" / "birdonly.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    write_json(out_dir / "birdonly_report.json", {
        "n_images": len(picked),
        "bird_boxes": sum(int(m["n_bird"]) for m in picked),
        "sources": sorted({m["source"] for m in picked}),
        "list": "processed/splits/birdonly.txt",
    })

    log(f"纯鸟子集 {len(picked)} 张（bird 框 {sum(int(m['n_bird']) for m in picked)} 个）")
    log(f"→ {out_dir / 'splits' / 'birdonly.txt'}")
    if len(picked) < 100:
        log("[warn] 样本少于 100 张，FAR 的置信区间会很宽，文档里要写明 n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
