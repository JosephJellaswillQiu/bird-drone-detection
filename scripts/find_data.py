#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""找数据：从 hf-mirror 和 zenodo 搜可下载的鸟/无人机检测数据集。

gpu-node 上 pypi 要镜像、huggingface.co 直连不通，但 hf-mirror.com 与 zenodo 可用。
这个脚本只查元数据，不下载，用来决定到底拿哪份数据。

    .venv/bin/python scripts/find_data.py
"""

import json
import urllib.parse
import urllib.request

HF = "https://hf-mirror.com/api/datasets"
ZEN = "https://zenodo.org/api/records"

HF_QUERIES = ["drone", "uav detection", "bird detection", "drone bird", "aerial object detection"]
ZEN_QUERIES = ["drone bird dataset", "bird drone detection"]


def get(url, timeout=25):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (birddrone-research)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_search(q):
    url = f"{HF}?search={urllib.parse.quote(q)}&limit=30&sort=downloads&direction=-1"
    try:
        return get(url)
    except Exception as e:  # noqa: BLE001
        print(f"  [HF] 查询失败 {q!r}: {type(e).__name__}: {e}")
        return []


def zen_search(q):
    url = f"{ZEN}?q={urllib.parse.quote(q)}&size=8&sort=mostrecent"
    try:
        return get(url).get("hits", {}).get("hits", [])
    except Exception as e:  # noqa: BLE001
        print(f"  [ZEN] 查询失败 {q!r}: {type(e).__name__}: {e}")
        return []


def main():
    print("=" * 78)
    print("HuggingFace（经 hf-mirror）数据集搜索")
    print("=" * 78)
    seen = set()
    for q in HF_QUERIES:
        rows = hf_search(q)
        hits = [r for r in rows if r.get("id") not in seen]
        if not hits:
            continue
        print(f"\n-- 关键词 {q!r}")
        for r in hits[:8]:
            seen.add(r["id"])
            print(f"  {r.get('downloads', 0):>8} dl  {r.get('likes', 0):>3} ♥  {r['id']}")

    print()
    print("=" * 78)
    print("Zenodo 记录搜索")
    print("=" * 78)
    for q in ZEN_QUERIES:
        rows = zen_search(q)
        print(f"\n-- 关键词 {q!r}")
        for r in rows[:6]:
            md = r.get("metadata", {})
            title = md.get("title", "")[:70]
            doi = r.get("doi", "")
            size = sum(f.get("size", 0) for f in r.get("files", [])) / 2**20
            print(f"  {r.get('id')}  {size:7.1f}MB  {doi}")
            print(f"      {title}")


if __name__ == "__main__":
    main()
