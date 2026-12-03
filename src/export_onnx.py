# -*- coding: utf-8 -*-
"""导出 ONNX 并测延迟（报告第 7 章用）。

    python src/export_onnx.py --weights runs/e0_bvbd/weights/best.pt --imgsz 640
    python src/export_onnx.py --weights ... --skip-bench      # 只导出

测三档：PyTorch-GPU(FP32)、PyTorch-GPU(FP16)、ONNX Runtime-CPU。
CPU 档慢了是正常的，报告里要用的是「能不能跑、跑多快」这个量级。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from _common import log, write_json  # noqa: E402


def bench_torch(weights, imgsz, device, half, warmup=5, runs=30):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights)).model.to(device).eval()
    if half:
        model.half()
    x = torch.zeros(1, 3, imgsz, imgsz, device=device)
    if half:
        x = x.half()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device != "cpu":
            torch.cuda.synchronize()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            if device != "cpu":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return {
        "backend": f"torch-{'gpu' if device != 'cpu' else 'cpu'}-{'fp16' if half else 'fp32'}",
        "latency_ms_mean": round(statistics.mean(ts), 3),
        "latency_ms_std": round(statistics.stdev(ts), 3) if len(ts) > 1 else 0.0,
        "fps": round(1000 / statistics.mean(ts), 1),
    }


def bench_onnx(onnx_path, imgsz, warmup=5, runs=30):
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        log("[warn] 没装 onnxruntime，跳过 CPU 测速："
            ".venv/bin/pip install onnxruntime -i https://mirror.sjtu.edu.cn/pypi/web/simple")
        return None

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return {
        "backend": "onnxruntime-cpu",
        "latency_ms_mean": round(statistics.mean(ts), 3),
        "latency_ms_std": round(statistics.stdev(ts), 3) if len(ts) > 1 else 0.0,
        "fps": round(1000 / statistics.mean(ts), 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出 ONNX 并测延迟")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=None, help="默认与权重同目录")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--report", default="results/export_bench.json")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        log("[ERROR] 没有 ultralytics")
        return 2

    model = YOLO(str(args.weights))
    n_par = sum(p.numel() for p in model.model.parameters())
    log(f"[model] 参数量 {n_par/1e6:.3f} M")

    onnx_path = model.export(format="onnx", imgsz=args.imgsz, opset=12,
                             simplify=True, dynamic=False)
    log(f"[export] {onnx_path}")
    size_mb = Path(onnx_path).stat().st_size / 2**20
    log(f"[export] 文件 {size_mb:.1f} MB")

    if args.skip_bench:
        return 0

    rows = []
    try:
        rows.append(bench_torch(args.weights, args.imgsz, "cuda:0", False))
    except Exception as e:  # noqa: BLE001
        log(f"[warn] GPU FP32 测速失败：{e}")
    try:
        rows.append(bench_torch(args.weights, args.imgsz, "cuda:0", True))
    except Exception as e:  # noqa: BLE001
        log(f"[warn] GPU FP16 测速失败：{e}")
    cpu = bench_onnx(onnx_path, args.imgsz)
    if cpu:
        rows.append(cpu)

    log("")
    log(f"{'后端':<26}{'均值(ms)':>10}{'标准差':>9}{'FPS':>9}")
    for r in rows:
        log(f"{r['backend']:<26}{r['latency_ms_mean']:>10.2f}{r['latency_ms_std']:>9.2f}{r['fps']:>9.1f}")

    write_json(ROOT / args.report, {
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "params_m": round(n_par / 1e6, 3),
        "onnx_mb": round(size_mb, 1),
        "rows": rows,
    })
    log(f"→ {ROOT / args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
