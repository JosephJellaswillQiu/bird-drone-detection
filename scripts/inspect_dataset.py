#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查看 HF 数据集的体积、文件结构与数据集卡片摘要，决定要不要下。

    .venv/bin/python scripts/inspect_dataset.py matisdsp/drone-bird-detection-dataset
"""

import json
import sys
import urllib.request

BASE = "https://hf-mirror.com"


def get(url, timeout=30, raw=False):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if raw:
        return data.decode("utf-8", "replace")
    return json.loads(data.decode("utf-8"))


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def inspect(repo):
    print("=" * 78)
    print(repo)
    print("=" * 78)

    try:
        info = get(f"{BASE}/api/datasets/{repo}")
    except Exception as e:  # noqa: BLE001
        print(f"  取元数据失败：{type(e).__name__}: {e}")
        return

    print(f"  下载量 {info.get('downloads')}  点赞 {info.get('likes')}  "
          f"更新时间 {str(info.get('lastModified'))[:10]}")
    tags = [t for t in info.get("tags", []) if t.startswith(("license:", "task_categories:",
                                                            "size_categories:", "modality:"))]
    if tags:
        print("  标签  " + ", ".join(tags))

    files = info.get("siblings") or []
    print(f"  文件数 {len(files)}")

    try:
        ts = get(f"{BASE}/api/datasets/{repo}/treesize/main")
        print(f"  总体积 {human(ts.get('size', 0))}")
    except Exception as e:  # noqa: BLE001
        print(f"  体积查询失败：{e}")

    exts = {}
    for f in files:
        p = f.get("rfilename", "")
        ext = ("." + p.rsplit(".", 1)[-1].lower()) if "." in p else "(dir)"
        exts[ext] = exts.get(ext, 0) + 1
    print("  扩展名分布 " + ", ".join(f"{k}:{v}" for k, v in sorted(
        exts.items(), key=lambda x: -x[1])[:8]))

    print("  前 20 个文件：")
    for f in files[:20]:
        print("    " + f.get("rfilename", ""))

    print("  --- README 摘要 ---")
    for name in ("README.md", "readme.md", "README.MD"):
        try:
            md = get(f"{BASE}/datasets/{repo}/raw/main/{name}", raw=True)
        except Exception:  # noqa: BLE001
            continue
        for line in md.splitlines()[:70]:
            if line.strip():
                print("    " + line[:110])
        break
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    for r in sys.argv[1:]:
        inspect(r)
