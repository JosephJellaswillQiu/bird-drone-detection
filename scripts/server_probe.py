#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gpu-node 环境探针：查清现有 conda 环境的包版本，决定复用还是新建隔离环境。

    scp server_probe.py gpu-node:/tmp/
    ssh gpu-node "~/.../jz/bin/python /tmp/server_probe.py"

不依赖任何第三方包。
"""

import importlib
import os
import platform
import shutil
import subprocess
import sys

MODS = ["torch", "torchvision", "numpy", "PIL", "cv2", "yaml", "matplotlib",
        "pandas", "scipy", "ultralytics", "tqdm", "requests", "pycocotools"]


def section(t):
    print(f"\n=== {t}")


def main():
    section("解释器")
    print("  exe     ", sys.executable)
    print("  version ", sys.version.split()[0])
    print("  platform", platform.platform())
    print("  prefix  ", sys.prefix)

    section("关键包")
    for m in MODS:
        try:
            mod = importlib.import_module(m)
            print(f"  {m:14s} {getattr(mod, '__version__', 'n/a')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {m:14s} -- ({type(e).__name__})")

    section("torch / CUDA")
    try:
        import torch
        print("  torch          ", torch.__version__)
        print("  cuda build     ", torch.version.cuda)
        print("  cudnn          ", torch.backends.cudnn.version())
        print("  cuda_available ", torch.cuda.is_available())
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU{i}           {p.name}  {p.total_memory / 2**30:.1f}GB  sm_{p.major}{p.minor}")
    except Exception as e:  # noqa: BLE001
        print("  无法导入 torch:", e)

    section("pip / venv")
    try:
        import pip
        print("  pip", pip.__version__)
    except Exception:  # noqa: BLE001
        print("  pip --  ")
    for mod in ("venv", "ensurepip", "virtualenv"):
        try:
            importlib.import_module(mod)
            print(f"  {mod:12s} OK")
        except Exception:  # noqa: BLE001
            print(f"  {mod:12s} --")

    section("磁盘")
    for p in (os.path.expanduser("~"), "/home"):
        try:
            t, u, f = shutil.disk_usage(p)
            print(f"  {p:28s} total {t/2**30:7.0f}GB  free {f/2**30:7.0f}GB")
        except Exception as e:  # noqa: BLE001
            print(f"  {p} -> {e}")

    section("镜像可达性")
    for url in ("https://mirror.sjtu.edu.cn/pypi/web/simple/",
                "https://pypi.org/simple/",
                "https://download.pytorch.org/whl/cu118/"):
        try:
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                                "--max-time", "8", url], capture_output=True, text=True, timeout=15)
            print(f"  {r.stdout.strip() or 'timeout':8s} {url}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERR      {url} ({e})")


if __name__ == "__main__":
    main()
