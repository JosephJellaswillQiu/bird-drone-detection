#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 hf-mirror 下载数据集到 data/raw/ 下。

gpu-node 上 huggingface.co 直连不通，必须走 HF_ENDPOINT=https://hf-mirror.com。
只用 huggingface_hub 做下载，不需要 transformers/datasets。

    .venv/bin/python scripts/download_data.py --list
    .venv/bin/python scripts/download_data.py --all
    .venv/bin/python scripts/download_data.py real      # 只下真实图
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# key -> (repo_id, local dir, allow_patterns)
SOURCES = {
    "real": (
        "matisdsp/drone-bird-detection-dataset",
        "birddrone_real",
        ["valid/*", "*.json", "README.md"],
    ),
    "synth": (
        "athkot/drone-vs-bird-synthetic-10k",
        "birddrone_synth",
        ["yolo/*", "README.md"],
    ),
}


def show_list():
    print(f"{'key':6s} {'本地目录':22s} {'允许文件':28s} repo")
    for k, (repo, sub, pats) in SOURCES.items():
        print(f"{k:6s} data/raw/{sub:12s} {','.join(pats):28s} {repo}")


def download(key: str):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少 huggingface_hub：.venv/bin/pip install huggingface_hub "
              "-i https://mirror.sjtu.edu.cn/pypi/web/simple")
        return False

    repo, sub, pats = SOURCES[key]
    dest = RAW / sub
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{key}] {repo}")
    print(f"    目标 {dest}")
    t0 = time.time()
    try:
        path = snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            local_dir=str(dest),
            allow_patterns=pats,
            endpoint=os.environ["HF_ENDPOINT"],
            max_workers=8,
        )
    except Exception as e:  # noqa: BLE001
        print(f"    失败：{type(e).__name__}: {e}")
        return False

    n = sum(1 for _ in Path(path).rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"    完成 {n} 个文件，{size/2**20:.1f} MB，{time.time()-t0:.0f}s")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", choices=list(SOURCES) + [[]], default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    print(f"HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
    if a.list or (not a.keys and not a.all):
        show_list()
        return 0

    keys = list(SOURCES) if a.all else a.keys
    ok = [download(k) for k in keys]
    print(f"\n成功 {sum(ok)}/{len(ok)}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
