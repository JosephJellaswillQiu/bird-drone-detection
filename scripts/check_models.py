#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型侧自检：P2 配置能否真的前向、预训练权重能否下载。

  .venv/bin/python scripts/check_models.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def head(t):
    print(f"\n=== {t}")


def check_p2():
    head("P2 配置前向传播")
    cfg = ROOT / "configs" / "models" / "yolov8n-p2.yaml"
    model = YOLO(str(cfg)).model
    det = model.model[-1]
    print(f"  检测头类别      {type(det).__name__}")
    print(f"  检测尺度数 nl   {det.nl}")

    model.eval().float()
    x = torch.zeros(1, 3, 640, 640)
    t0 = time.time()
    with torch.no_grad():
        y = model(x)
    dt = (time.time() - t0) * 1000
    print(f"  前向输出类型    {type(y).__name__}")
    if isinstance(y, (list, tuple)):
        for i, f in enumerate(y):
            if hasattr(f, "shape"):
                print(f"    输出[{i}] tensor shape {tuple(f.shape)}")
            elif isinstance(f, dict):
                print(f"    输出[{i}] dict keys {list(f.keys())}")
            else:
                print(f"    输出[{i}] {type(f).__name__}")
    else:
        print(f"  输出 shape     {tuple(y.shape)}")
    # 锚点总数应当等于 sum((640/s)^2)，用来确认 4 个尺度都接进了检测头
    if isinstance(y, (list, tuple)) and hasattr(y[0], "shape"):
        n_anchor = y[0].shape[-1]
        expect = sum(int((640 / s) ** 2) for s in det.stride.tolist())
        print(f"  锚点数          {n_anchor}（期望 {expect}）")
        if n_anchor != expect:
            print("  -> 锚点数不匹配，检测头接线有问题")
    print(f"  推断 stride     {det.stride.tolist()}")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  参数量          {n_par/1e6:.3f} M")
    print(f"  CPU 单帧耗时     {dt:.0f} ms")

    strides = [float(s) for s in det.stride.tolist()]
    ok = strides == [4.0, 8.0, 16.0, 32.0]
    print(f"  -> stride 是否为 [4,8,16,32]：{'是' if ok else '否 ' + str(strides)}")
    return ok


def check_gpu():
    head("GPU 前向（CUDA_VISIBLE_DEVICES 生效时只看得到 1 张）")
    model = YOLO(str(ROOT / "configs" / "models" / "yolov8n-p2.yaml")).model
    dev = "cuda:0"
    model.to(dev).eval()
    x = torch.zeros(1, 3, 640, 640, device=dev)
    torch.cuda.synchronize()
    for _ in range(3):
        with torch.no_grad():
            model(x)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        with torch.no_grad():
            model(x)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 10 * 1000
    mem = torch.cuda.max_memory_allocated() / 2**30
    print(f"  batch=1 单帧     {dt:.1f} ms  ({1000/dt:.0f} FPS)")
    print(f"  显存峰值         {mem:.2f} GB")
    return True


def check_weights(names=("yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "rtdetr-l.pt")):
    head("预训练权重下载")
    ok = True
    for n in names:
        try:
            t0 = time.time()
            m = YOLO(n)
            path = Path(getattr(m, "ckpt_path", n))
            size = path.stat().st_size / 2**20 if path.exists() else -1
            print(f"  {n:12s} OK  {size:6.1f} MB  {time.time()-t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {n:12s} FAIL  {type(e).__name__}: {str(e)[:120]}")
    return ok


if __name__ == "__main__":
    r1 = check_p2()
    r2 = check_gpu()
    r3 = check_weights()
    print("\n汇总：P2=%s GPU=%s 权重=%s" % (
        "OK" if r1 else "BAD", "OK" if r2 else "BAD", "OK" if r3 else "BAD"))
    raise SystemExit(0 if (r1 and r2 and r3) else 1)
