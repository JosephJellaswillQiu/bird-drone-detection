# -*- coding: utf-8 -*-
"""训练入口（Ultralytics 包装）。所有实验都用同一套超参，只改实验矩阵里指定的变量。

示例：
  python src/train.py --data data/processed/data.yaml --model yolov8n.pt \
      --imgsz 640 --epochs 100 --batch 16 --name e0_baseline

  python src/train.py --data data/processed/data.yaml --model configs/models/yolov8n-p2.yaml \
      --imgsz 640 --name e3_p2head
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from _common import ensure_dir, log, write_json  # noqa: E402


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "not-a-git-repo"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLO 训练包装器")
    ap.add_argument("--data", default="data/processed/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="模型名或 yaml 路径")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", required=True, help="实验编号，如 e0_baseline")
    ap.add_argument("--cache", action="store_true", help="小数据集可开，省磁盘 IO")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--aug", default="default", choices=["default", "strong"])
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        log("[ERROR] 没有 ultralytics。先在服务器上跑 scripts/setup_env.sh")
        return 2

    data_path = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not Path(data_path).exists():
        log(f"[ERROR] 找不到数据配置 {data_path}")
        return 2

    aug = dict(
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
        perspective=0.0, flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.1, copy_paste=0.0, erasing=0.4,
        auto_augment="randaugment",
    )
    if args.aug == "strong":
        aug.update(scale=0.7, mosaic=1.0, mixup=0.15, erasing=0.5)

    model = YOLO(str(args.model))
    log(f"[train] model={args.model} data={data_path} imgsz={args.imgsz} name={args.name}")

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        optimizer="SGD",
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        amp=True,
        cache=args.cache,
        project=str(ROOT / args.project),
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        plots=True,
        verbose=True,
        **aug,
    )

    # Ultralytics 遇到同名目录会自动加 -2 后缀，元数据必须写到真实目录
    run_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", ROOT / args.project / args.name))
    ensure_dir(run_dir)
    write_json(run_dir / "run_meta.json", {
        "args": vars(args),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data_yaml": str(data_path),
    })
    log(f"[train] 完成，产物在 {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
