# -*- coding: utf-8 -*-
"""类别感知过采样（实验 E1）。

做法不复杂但有效：把「含鸟图像」在训练清单里重复 k 份。Ultralytics 每轮按清单
随机取图，同一张图被抽中的概率随之升高，等效于对 bird 类加权采样；因为每轮
都会重新做随机增强，重复项不会变成简单的同一张图。

  python tools/oversample_birds.py --data-root data --factor 2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import log, read_csv, write_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="含鸟图像过采样")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--factor", type=int, default=2, help="含鸟图像额外重复的份数")
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    meta = read_csv(data_root / "processed" / "meta.csv")
    train = [m for m in meta if m["split"] == "train"]
    # 清单里必须写绝对路径：Ultralytics 读 .txt 时按原样使用，不会拼 data.yaml 的 path。
    # 之前这里写的是相对路径，训练直接报 "ignoring corrupt image"，一张图都读不到。
    base = [(data_root / m["image"]).as_posix() for m in train]
    bird = [(data_root / m["image"]).as_posix() for m in train if int(m["n_bird"]) > 0]

    if not bird:
        raise SystemExit("train 里没有含鸟图像，E1 无从谈起：先补鸟类数据")

    lines = list(base)
    for _ in range(args.factor):
        lines.extend(bird)

    out = data_root / "processed" / "splits" / "train_e1.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_src = (data_root / "processed" / "data.yaml").read_text(encoding="utf-8")
    (data_root / "processed" / "data_e1.yaml").write_text(
        yaml_src.replace("train: processed/splits/train.txt", "train: processed/splits/train_e1.txt"),
        encoding="utf-8")

    # 采样后每个 batch 里含鸟样本的期望占比，写进文档用
    share = len(bird) * (1 + args.factor) / len(lines)
    write_json(data_root / "processed" / "oversample_report.json", {
        "train_images": len(base),
        "train_with_bird": len(bird),
        "factor": args.factor,
        "list_len": len(lines),
        "expected_bird_image_share": round(share, 4),
    })
    log(f"train {len(base)} 张，其中含鸟 {len(bird)} 张；过采样 {args.factor} 份后清单 {len(lines)} 行")
    log(f"每个 batch 中含鸟图像的期望占比约 {share:.1%}")
    log(f"→ {out}  以及 processed/data_e1.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
