# -*- coding: utf-8 -*-
"""跨源去重 + 按视频序列划分 + 生成 meta.csv / splits / data.yaml。

用法：

  python tools/dedup_and_split.py \
      --data-root data \
      --stages data/stage/avss2021 data/stage/birddrone data/stage/roboflow \
      --dedup-threshold 8 --seed 0

产物（默认写在 <data-root>/processed/ 下）：
  meta.csv                      每张图的来源/序列/框数/划分/pHash
  splits/train.txt val.txt test.txt   相对 <data-root> 的图片路径清单
  data.yaml                     给 Ultralytics 用
  report.json                   去重与划分报告（文档里要引用这些数字）
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    CLASSES, INDEX_FIELDS, META_FIELDS, ensure_dir, log, read_csv, rel_posix,
    write_csv, write_json,
)

# ---------------------------------------------------------------- pHash


def _dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    c[0, :] /= np.sqrt(2.0)
    return c


_DCT = _dct_matrix(32)


def phash(path) -> int:
    """64 位感知哈希。用 32x32 灰度图的二维 DCT 低频 8x8 与中位数比较。"""
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = _DCT @ a @ _DCT.T
    low = d[:8, :8].flatten()
    bits = (low > np.median(low[1:])).astype(np.uint64)
    bits[0] = 0
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return int(val)


def _popcount(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a).astype(np.int32)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    b = a.view(np.uint8).reshape(a.shape + (8,))
    return table[b].sum(axis=-1, dtype=np.int32)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def group_near_duplicates(hashes, threshold: int, ws=None, hs=None,
                          chunk: int = 256) -> list[int]:
    """返回每个下标的组代表。同组内取下标最小者（= 优先级最高的来源）。

    只靠 pHash 在「大片纯天空」的图像上会误杀：不同的无人机摆在不同位置，
    全局低频结构可能几乎一样。所以再加一道形状约束——尺寸比在 0.5~2 倍内、
    长宽比差不超过 6%，才认作同一张图的不同副本。
    """
    n = len(hashes)
    if n == 0:
        return []
    uf = UnionFind(n)
    arr = np.asarray(hashes, dtype=np.uint64)
    if threshold >= 0:
        for i0 in range(0, n, chunk):
            block = arr[i0:i0 + chunk][:, None] ^ arr[None, :]
            close = _popcount(block) <= threshold
            if ws is not None and hs is not None and close.any():
                w = np.asarray(ws, dtype=np.float64)
                h = np.asarray(hs, dtype=np.float64)
                wi = np.maximum(w[i0:i0 + chunk], 1.0)[:, None]
                hi = np.maximum(h[i0:i0 + chunk], 1.0)[:, None]
                wj = np.maximum(w, 1.0)[None, :]
                hj = np.maximum(h, 1.0)[None, :]
                wr, hr = wi / wj, hi / hj
                same_scale = (wr >= 0.5) & (wr <= 2.0) & (hr >= 0.5) & (hr <= 2.0)
                same_ar = np.abs(np.log((wi / hi) / (wj / hj))) <= np.log(1.06)
                close = close & same_scale & same_ar
            rows, cols = np.nonzero(close)
            for r, c in zip(rows.tolist(), cols.tolist()):
                gi, gj = i0 + r, c
                if gj > gi:
                    uf.union(gi, gj)
    return [uf.find(i) for i in range(n)]


def compute_hashes(abs_paths, cache_path=None, workers: int = 8) -> list[int]:
    cache = {}
    if cache_path and Path(cache_path).exists():
        import json
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        log(f"[hash] 读缓存 {len(cache)} 条")

    todo = [p for p in abs_paths if p.as_posix() not in cache]
    if todo:
        def work(p):
            try:
                return p.as_posix(), phash(p)
            except Exception as e:  # noqa: BLE001
                log(f"[warn] phash 失败 {p}: {e}")
                return p.as_posix(), 0

        log(f"[hash] 计算 {len(todo)} 张（并发 {workers}）")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for key, val in ex.map(work, todo):
                cache[key] = val
        if cache_path:
            import json
            ensure_dir(Path(cache_path).parent)
            Path(cache_path).write_text(json.dumps(cache), encoding="utf-8")

    return [cache.get(p.as_posix(), 0) for p in abs_paths]


# ---------------------------------------------------------------- split


def split_rows(rows, ratios, seed: int) -> tuple[dict[str, list[int]], list[str]]:
    """按序列整组划分；只有一个序列时退化为按图随机划分。"""
    import random

    names = ["train", "val", "test"]
    total = len(rows)
    targets = {n: r * total for n, r in zip(names, ratios)}

    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["seq"]].append(i)
    notes = []

    if len(groups) < 3:
        notes.append(
            f"只有 {len(groups)} 个序列，无法整序列划分，已退化为按图随机划分（指标会偏乐观）"
        )
        idx = list(range(total))
        random.Random(seed).shuffle(idx)
        n_train = int(round(targets["train"]))
        n_val = int(round(targets["val"]))
        assign = {}
        for k, i in enumerate(idx):
            assign[i] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
        out = defaultdict(list)
        for i, s in assign.items():
            out[s].append(i)
        return dict(out), notes

    keys = list(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    filled = {n: 0 for n in names}
    out = defaultdict(list)
    for k in keys:
        best = max(names, key=lambda n: targets[n] - filled[n])
        if filled[best] >= targets[best] and best == "test":
            best = max(names, key=lambda n: targets[n] - filled[n])
        out[best].extend(groups[k])
        filled[best] += len(groups[k])

    for n in names:
        if not out[n]:
            notes.append(f"{n} 划分为空，请检查序列粒度或比例")
    return dict(out), notes


# ---------------------------------------------------------------- yaml


def write_data_yaml(path, data_root: Path, names=CLASSES) -> None:
    lines = [
        "# 由 tools/dedup_and_split.py 自动生成，请勿手改",
        f"path: {Path(data_root).resolve().as_posix()}",
        "train: processed/splits/train.txt",
        "val: processed/splits/val.txt",
        "test: processed/splits/test.txt",
        "names:",
    ]
    for i, n in enumerate(names):
        lines.append(f"  {i}: {n}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="跨源去重 + 按序列划分")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--stages", nargs="+", required=True, help="convert_to_yolo 的输出目录，顺序即去重优先级")
    ap.add_argument("--out", default=None, help="默认 <data-root>/processed")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedup-threshold", type=int, default=4,
                    help="汉明距离阈值，-1 表示不去重；天空背景多时建议 3~4")
    ap.add_argument("--max-remove-ratio", type=float, default=0.25,
                    help="去重比例超过该值就中止，防止把数据集误删空")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split-map", help="按阶段目录名固定划分，如 bvbd_train=train,bvbd_val=val,bvbd_test=test")
    ap.add_argument("--hash-cache", default=None)
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out).resolve() if args.out else data_root / "processed"
    ensure_dir(out_dir / "splits")
    cache = args.hash_cache or (out_dir / "phash_cache.json").as_posix()

    rows, abs_paths = [], []
    for prio, stage in enumerate(args.stages):
        idx = Path(stage) / "index.csv"
        if not idx.exists():
            raise SystemExit(f"缺少 {idx}，先跑 convert_to_yolo.py")
        part = read_csv(idx)
        base = Path(stage).resolve()
        for r in part:
            r["_priority"] = prio
            r["_abs"] = (base / r["image"]).resolve()
            r["_stage"] = base.name
            rows.append(r)
            abs_paths.append(r["_abs"])
    log(f"[load] {len(rows)} 张图，来自 {len(args.stages)} 个阶段目录")

    hashes = compute_hashes(abs_paths, cache, args.workers)
    ws = [float(r["width"]) for r in rows]
    hs = [float(r["height"]) for r in rows]
    reps = group_near_duplicates(hashes, args.dedup_threshold, ws, hs)

    groups: dict[int, list[int]] = defaultdict(list)
    for i, rep in enumerate(reps):
        groups[rep].append(i)

    kept, removed_log = [], []
    for rep, members in groups.items():
        members.sort(key=lambda i: (rows[i]["_priority"], -int(rows[i]["n_drone"]) - int(rows[i]["n_bird"])))
        kept.append(members[0])
        for m in members[1:]:
            removed_log.append({"kept": rows[members[0]]["stem"], "removed": rows[m]["stem"],
                                "removed_source": rows[m]["source"], "kept_source": rows[members[0]]["source"]})
    kept.sort()
    dedup_rows = [rows[i] for i in kept]
    remove_ratio = len(removed_log) / max(1, len(rows))
    log(f"[dedup] 保留 {len(dedup_rows)}，删除近重复 {len(removed_log)}（{remove_ratio:.1%}）")
    if remove_ratio > args.max_remove_ratio:
        log("[ERROR] 去重比例过高，疑似误杀（纯天空背景会让 pHash 大量碰撞）。已中止。")
        log("        排查：1) 把 --dedup-threshold 降到 2~3；2) 用 --dedup-threshold -1 先跳过；")
        log("        3) 看 report.json 里的 removed_examples 是否真是同一张图。")
        raise SystemExit(3)

    assign, notes = split_rows(dedup_rows, args.ratios, args.seed)
    for n in notes:
        log(f"[split][note] {n}")

    if args.split_map:
        # 有些数据集自带官方 train/valid/test，不该再随机重切。
        # 这里按阶段目录名强制指定，剩下没指定的才参与贪心划分。
        smap = {}
        for pair in args.split_map.split(","):
            if "=" not in pair:
                raise SystemExit(f"--split-map 格式应为 阶段名=划分，收到 {pair!r}")
            k, v = pair.split("=", 1)
            k, v = k.strip(), v.strip()
            if v not in ("train", "val", "test"):
                raise SystemExit(f"划分只能是 train/val/test，收到 {v!r}")
            smap[k] = v

        forced = {i: smap[r["_stage"]] for i, r in enumerate(dedup_rows) if r["_stage"] in smap}
        if forced:
            for s in ("train", "val", "test"):
                assign[s] = [i for i in assign.get(s, []) if i not in forced]
            for i, s in forced.items():
                assign.setdefault(s, []).append(i)
            log(f"[split] 按 --split-map 固定 {len(forced)} 张，其余 {len(dedup_rows) - len(forced)} 张仍走贪心划分")

    for split, idxs in assign.items():
        for i in idxs:
            dedup_rows[i]["split"] = split

    meta = []
    for r, h in zip(dedup_rows, [hashes[i] for i in kept]):
        row = {k: r.get(k, "") for k in META_FIELDS}
        row["image"] = rel_posix(r["_abs"], data_root)
        row["label"] = row["image"].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        row["phash"] = f"{h:016x}"
        row["split"] = r.get("split", "")
        meta.append(row)
    write_csv(out_dir / "meta.csv", meta, META_FIELDS)

    for split in ("train", "val", "test"):
        # Ultralytics 读 .txt 清单时按原样使用路径，不会拼 data.yaml 里的 path，
        # 所以清单里必须写绝对路径（相对路径会让它去 CWD 找文件）。
        lines = sorted((data_root / m["image"]).as_posix()
                       for m in meta if m["split"] == split)
        (out_dir / "splits" / f"{split}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        log(f"[split] {split:5s} {len(lines):6d} 张")

    write_data_yaml(out_dir / "data.yaml", data_root)

    report = {
        "n_total": len(rows),
        "n_keep": len(dedup_rows),
        "n_removed": len(removed_log),
        "dedup_threshold": args.dedup_threshold,
        "ratios": args.ratios,
        "seed": args.seed,
        "per_split": {},
        "removed_examples": removed_log[:20],
        "notes": notes,
    }
    for split in ("train", "val", "test"):
        sub = [m for m in meta if m["split"] == split]
        report["per_split"][split] = {
            "images": len(sub),
            "drone_boxes": sum(int(m["n_drone"]) for m in sub),
            "bird_boxes": sum(int(m["n_bird"]) for m in sub),
            "sequences": len({m["seq"] for m in sub}),
        }
    write_json(out_dir / "report.json", report)

    test_bird = report["per_split"]["test"]["bird_boxes"]
    if test_bird < 30:
        log(f"[warn] test 里只有 {test_bird} 个 bird 框，AP_bird 会不稳定；建议补充鸟类数据")
    log(f"完成 → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
