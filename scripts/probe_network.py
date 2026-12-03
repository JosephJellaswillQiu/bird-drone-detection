#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐条实测各数据源在本机上的真实可达性，别再靠推断。

对每个目标做一次真实请求（HEAD 或下载前 N KB），记录状态码、耗时与实际速度。
输出一张表，用来判断「拿不到」到底是网络问题还是账号问题。

    .venv/bin/python scripts/probe_network.py
"""

import concurrent.futures as cf
import json
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
TIMEOUT = 12
SAMPLE_BYTES = 2 * 1024 * 1024  # 最多读 2MB 用来测速

# label, url, 是否下载测速
TARGETS = [
    ("GitHub 发布页", "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt", True),
    ("raw.githubusercontent", "https://raw.githubusercontent.com/ultralytics/ultralytics/main/README.md", False),
    ("huggingface.co 直连", "https://huggingface.co/api/datasets?limit=1", False),
    ("hf-mirror.com", "https://hf-mirror.com/api/datasets?limit=1", False),
    ("Kaggle 站点", "https://www.kaggle.com/", False),
    ("Kaggle API(匿名)", "https://www.kaggle.com/api/v1/datasets/list?search=drone", False),
    ("Roboflow API", "https://api.roboflow.com/", False),
    ("Roboflow Universe", "https://universe.roboflow.com/", False),
    ("IEEE DataPort", "https://ieee-dataport.org/", False),
    ("Google Drive", "https://drive.google.com/", False),
    ("Zenodo", "https://zenodo.org/api/records?q=drone&size=1", False),
    ("ModelScope 魔搭", "https://modelscope.cn/api/v1/datasets?PageSize=1", False),
    ("OpenXLab", "https://openxlab.org.cn/", False),
    ("阿里云天池", "https://tianchi.aliyun.com/", False),
    ("DatasetNinja", "https://datasetninja.com/", False),
    ("CVUT(cmp.felk)", "http://cmp.felk.cvut.cz/", False),
]


def probe(item):
    label, url, measure = item
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            status = r.status
            n = 0
            if measure:
                while n < SAMPLE_BYTES:
                    chunk = r.read(64 * 1024)
                    if not chunk:
                        break
                    n += len(chunk)
            else:
                n = len(r.read(2048))
            dt = time.time() - t0
            speed = (n / dt / 1024) if (measure and dt > 0 and n) else None
            return (label, str(status), dt, n, speed, "")
    except urllib.error.HTTPError as e:
        return (label, f"HTTP {e.code}", time.time() - t0, 0, None, "")
    except urllib.error.URLError as e:
        return (label, "无法连接", time.time() - t0, 0, None, str(e.reason)[:48])
    except Exception as e:  # noqa: BLE001
        return (label, "超时/异常", time.time() - t0, 0, None, type(e).__name__)


def main():
    print(f"逐条实测（超时 {TIMEOUT}s，测速最多读 {SAMPLE_BYTES//1024} KB）\n")
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(probe, TARGETS))

    w = max(len(r[0]) for r in rows) + 2
    print(f"{'目标':<{w}}{'状态':<14}{'耗时':>8}  {'速度':>12}  备注")
    print("-" * (w + 50))
    for label, status, dt, n, speed, err in rows:
        sp = f"{speed:,.0f} KB/s" if speed else "-"
        print(f"{label:<{w}}{status:<14}{dt:7.1f}s  {sp:>12}  {err}")

    ok = sum(1 for r in rows if r[1] == "200")
    print(f"\n可达 {ok}/{len(rows)}")


if __name__ == "__main__":
    main()
