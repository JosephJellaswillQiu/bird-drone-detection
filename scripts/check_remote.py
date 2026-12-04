#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查 GitHub 仓库状态：是否公开、默认分支、最近几个提交。

    .venv/bin/python check_remote.py JosephJellaswillQiu/bird-drone-detection
"""

import json
import sys
import urllib.request

UA = {"User-Agent": "birddrone-check", "Accept": "application/vnd.github+json"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def main(repo):
    base = f"https://api.github.com/repos/{repo}"
    try:
        info = get(base)
    except Exception as e:  # noqa: BLE001
        print(f"取仓库信息失败：{type(e).__name__}: {e}")
        return 1

    print(f"仓库      {repo}")
    print(f"可见性    {'私有' if info.get('private') else '公开'}")
    print(f"默认分支  {info.get('default_branch')}")
    print(f"大小      {round(info.get('size', 0) / 1024, 2)} MB")
    print(f"推送时间  {info.get('pushed_at')}")

    try:
        commits = get(f"{base}/commits?per_page=5")
    except Exception as e:  # noqa: BLE001
        print(f"取提交列表失败：{e}")
        return 1

    print(f"\n最近 {len(commits)} 个提交：")
    for c in commits:
        sha = c["sha"][:7]
        msg = c["commit"]["message"].splitlines()[0][:60]
        date = c["commit"]["author"]["date"]
        print(f"  {sha}  {date}  {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "JosephJellaswillQiu/bird-drone-detection"))
