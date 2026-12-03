#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快速看一眼 COCO 标注：类别、图片数、每类框数、尺寸分布。

    .venv/bin/python scripts/peek_coco.py data/raw/birddrone_real/valid/_annotations.coco.json
"""

import json
import sys
from collections import Counter


def main(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
    imgs = d.get("images", [])
    anns = d.get("annotations", [])

    print(f"文件      {path}")
    print(f"图像数    {len(imgs)}")
    print(f"标注数    {len(anns)}")
    print(f"类别      {cats}")

    per_cat = Counter(cats.get(a.get("category_id"), "?") for a in anns)
    print("每类框数  " + ", ".join(f"{k}={v}" for k, v in per_cat.most_common()))

    with_box = {a["image_id"] for a in anns}
    print(f"含框图像  {len(with_box)} / {len(imgs)}  （空图 {len(imgs) - len(with_box)}）")

    per_img = Counter(a["image_id"] for a in anns)
    dist = Counter(per_img.get(i.get("id"), 0) for i in imgs)
    print("每图目标数 " + ", ".join(f"{k}个={dist[k]}张" for k in sorted(dist)[:8]))

    ws = Counter((i.get("width"), i.get("height")) for i in imgs)
    print("分辨率     " + ", ".join(f"{w}x{h}={n}张" for (w, h), n in ws.most_common(5)))

    if anns:
        areas = sorted((a["bbox"][2] * a["bbox"][3]) for a in anns if len(a.get("bbox", [])) == 4)
        if areas:
            import statistics
            print(f"框面积    中位数 {statistics.median(areas):.0f} px²，"
                  f"最小 {areas[0]:.0f}，最大 {areas[-1]:.0f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    for p in sys.argv[1:]:
        main(p)
        print()
