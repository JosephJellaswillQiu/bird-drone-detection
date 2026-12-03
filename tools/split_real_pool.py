# -*- coding: utf-8 -*-
"""把「只有一个序列」的真实图池，拆成 train/val/test。

背景：真实集（birddrone_real）没有视频序列元数据，整体只有一个序列，
`dedup_and_split.py` 的贪心划分会把它整块塞进 test，导致训练集里一张真实图都没有。
但直接随机拆又会把同一段视频的相邻帧拆到训练和测试两边，造成泄漏、指标虚高。

做法：用感知哈希做**宽松聚类**（阈值比去重时大），把视觉上相近的帧聚成「伪序列」，
再整簇分配到 train/val/test。这样既让真实数据进入训练，又避免帧级泄漏。

    python tools/split_real_pool.py --data-root data --dry-run
    python tools/split_real_pool.py --data-root data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import META_FIELDS, log, read_csv, write_csv, write_json  # noqa: E402
from dedup_and_split import group_near_duplicates, write_data_yaml  # noqa: E402

NAMES = ["train", "val", "test"]


def assign_groups(sizes, ratios, seed):
    """按簇大小贪心分配，尽量贴比例。返回 簇下标 → split。"""
    total = sum(sizes)
    targets = {n: r * total for n, r in zip(NAMES, ratios)}
    order = list(range(len(sizes)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: sizes[i], reverse=True)

    filled = {n: 0 for n in NAMES}
    out = {}
    for i in order:
        best = max(NAMES, key=lambda n: targets[n] - filled[n])
        out[i] = best
        filled[best] += sizes[i]
    return out, filled


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="真实图池按伪序列重新划分")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--source", default="birddrone_real", help="要重划的 source 名")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.6, 0.2, 0.2])
    ap.add_argument("--pseudo-seq-threshold", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    meta_path = data_root / "processed" / "meta.csv"
    if not meta_path.exists():
        raise SystemExit(f"找不到 {meta_path}")
    meta = read_csv(meta_path)

    idx = [i for i, m in enumerate(meta) if m["source"] == args.source]
    if not idx:
        raise SystemExit(f"meta.csv 里没有 source={args.source} 的样本，现有 source："
                         f"{sorted({m['source'] for m in meta})}")
    log(f"[load] {args.source} 共 {len(idx)} 张，当前划分 "
        f"{ {s: sum(1 for i in idx if meta[i]['split'] == s) for s in NAMES} }")

    hashes = [int(meta[i]["phash"], 16) for i in idx]
    ws = [int(meta[i]["width"]) for i in idx]
    hs = [int(meta[i]["height"]) for i in idx]
    reps = group_near_duplicates(hashes, args.pseudo_seq_threshold, ws, hs)

    groups = defaultdict(list)
    for k, rep in enumerate(reps):
        groups[rep].append(k)
    sizes = [len(v) for v in groups.values()]
    log(f"[cluster] 伪序列 {len(groups)} 个，最大 {max(sizes)} 张，中位数 "
        f"{sorted(sizes)[len(sizes)//2]} 张")

    assign, filled = assign_groups(sizes, args.ratios, args.seed)
    for gi, split in assign.items():
        for k in list(groups.values())[gi]:
            meta[idx[k]]["split"] = split

    stat = {s: {"images": sum(1 for i in idx if meta[i]["split"] == s),
                "drone": sum(int(meta[i]["n_drone"]) for i in idx if meta[i]["split"] == s),
                "bird": sum(int(meta[i]["n_bird"]) for i in idx if meta[i]["split"] == s)}
            for s in NAMES}
    for s in NAMES:
        log(f"[split] {s:5s} 真实图 {stat[s]['images']:4d}  drone 框 {stat[s]['drone']:4d}  "
            f"bird 框 {stat[s]['bird']:3d}")

    if args.dry_run:
        log("[dry-run] 不写文件")
        return 0

    write_csv(meta_path, meta, META_FIELDS)
    for s in NAMES:
        # 同 dedup_and_split：清单里写绝对路径，Ultralytics 不会拼接 path
        lines = sorted((data_root / m["image"]).as_posix()
                       for m in meta if m["split"] == s)
        (data_root / "processed" / "splits" / f"{s}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        log(f"[write] {s}.txt {len(lines)} 行")
    write_data_yaml(data_root / "processed" / "data.yaml", data_root)

    write_json(data_root / "processed" / "split_real_report.json", {
        "source": args.source,
        "ratios": args.ratios,
        "pseudo_seq_threshold": args.pseudo_seq_threshold,
        "n_clusters": len(groups),
        "per_split": stat,
    })
    log(f"[warn] 真实 bird 框总共只有 {sum(stat[s]['bird'] for s in NAMES)} 个，"
        f"AP_bird 与 FAR 的置信区间会很宽，写文档时要给出样本数")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
