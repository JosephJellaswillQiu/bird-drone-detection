#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查 Kaggle 上有哪些鸟/无人机检测数据集（匿名 API 可列，下载需 token）。

    .venv/bin/python scripts/kaggle_search.py
"""

import json
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120"}
API = "https://www.kaggle.com/api/v1/datasets/list"
QUERIES = ["drone bird", "bird drone detection", "drone detection", "bird detection yolo", "uav bird"]


def search(q, page_size=12):
    url = f"{API}?search={urllib.parse.quote(q)}&pageSize={page_size}&sortBy=hottest"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def human(n):
    n = float(n or 0)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{u}"
        n /= 1024
    return f"{n:.0f}TB"


def main():
    for q in QUERIES:
        print("=" * 78)
        print(f"关键词 {q!r}")
        print("=" * 78)
        try:
            rows = search(q)
        except Exception as e:  # noqa: BLE001
            print(f"  查询失败：{type(e).__name__}: {e}")
            continue
        if not rows:
            print("  无结果")
            continue
        for d in rows:
            ref = d.get("ref", "?")
            size = human(d.get("totalBytes"))
            dl = d.get("downloadCount", 0)
            title = (d.get("title") or "")[:56]
            print(f"  {ref:<52} {size:>8}  {dl:>6} dl  {title}")
        print()


if __name__ == "__main__":
    main()
