# -*- coding: utf-8 -*-
"""上服务器后第一件事：跑这个自检。

  python tools/preflight.py --data-root data

它会检查 GPU / 驱动 / torch / ultralytics / 数据集 / P2 配置能否加载 / 磁盘余量，
并把结果写成 preflight_report.json —— 文档「实验环境」一节直接引用这份结果。
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import log, read_csv, write_json  # noqa: E402

OK, WARN, BAD = "OK", "WARN", "BAD"


def check_python(rep):
    v = sys.version_info
    status = OK if v >= (3, 9) else BAD
    rep["python"] = {"version": platform.python_version(), "status": status,
                     "platform": platform.platform()}
    log(f"[{status}] Python {platform.python_version()}  ({platform.platform()})")


def check_torch(rep, allow_cpu: bool):
    try:
        import torch
    except ImportError:
        rep["torch"] = {"status": BAD, "error": "import torch 失败"}
        log("[BAD ] torch 未安装：先跑 scripts/setup_env.sh")
        return False

    info = {"version": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None), "devices": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({
                "index": i, "name": p.name,
                "total_mem_gb": round(p.total_memory / 2**30, 1),
                "capability": f"{p.major}.{p.minor}",
            })
        info["status"] = OK
        for d in info["devices"]:
            log(f"[OK  ] GPU {d['index']}: {d['name']}  {d['total_mem_gb']}GB  sm_{d['capability']}")
        log(f"[OK  ] torch {info['version']}  CUDA {info['cuda_version']}  cuDNN {torch.backends.cudnn.version()}")
    else:
        info["status"] = WARN if allow_cpu else BAD
        log(f"[{info['status']}] torch {info['version']} 但 CUDA 不可用（驱动或 CUDA 版本不匹配）")
    rep["torch"] = info
    return info["cuda_available"]


def check_ultralytics(rep):
    try:
        import ultralytics
        rep["ultralytics"] = {"status": OK, "version": ultralytics.__version__}
        log(f"[OK  ] ultralytics {ultralytics.__version__}")
    except ImportError as e:
        rep["ultralytics"] = {"status": BAD, "error": str(e)}
        log("[BAD ] ultralytics 未安装")


def check_yaml_load(rep):
    cfg = ROOT / "configs" / "models" / "yolov8n-p2.yaml"
    if not cfg.exists():
        rep["p2_config"] = {"status": WARN, "error": "配置文件不存在"}
        log("[WARN] 找不到 configs/models/yolov8n-p2.yaml")
        return
    try:
        from ultralytics import YOLO
        model = YOLO(str(cfg))
        n_params = sum(p.numel() for p in model.model.parameters())
        n_scales = len(model.model.model[-1].stride) if hasattr(model.model.model[-1], "stride") else -1
        rep["p2_config"] = {"status": OK, "path": str(cfg), "params_m": round(n_params / 1e6, 3),
                            "detect_scales": n_scales}
        log(f"[OK  ] P2 配置可加载：{n_params/1e6:.2f}M 参数，{n_scales} 个检测尺度")
    except Exception as e:  # noqa: BLE001
        rep["p2_config"] = {"status": BAD, "error": f"{type(e).__name__}: {e}"}
        log(f"[BAD ] P2 配置加载失败：{e}\n        E3 请改用 --model yolov8n.pt --imgsz 1024 做小目标对照")


def check_dataset(rep, data_root: Path):
    meta = data_root / "processed" / "meta.csv"
    yaml = data_root / "processed" / "data.yaml"
    if not meta.exists():
        rep["dataset"] = {"status": WARN, "error": f"缺少 {meta}"}
        log(f"[WARN] 还没有数据集产物（{meta} 不存在），先跑转换与划分")
        return
    rows = read_csv(meta)
    per = {}
    for s in ("train", "val", "test"):
        sub = [r for r in rows if r.get("split") == s]
        per[s] = {
            "images": len(sub),
            "drone_boxes": sum(int(r["n_drone"]) for r in sub),
            "bird_boxes": sum(int(r["n_bird"]) for r in sub),
        }
    status = OK
    if per["test"]["bird_boxes"] < 50:
        status = WARN
    rep["dataset"] = {"status": status, "yaml": str(yaml), "yaml_exists": yaml.exists(),
                      "per_split": per}
    log(f"[{status}] 数据集 train {per['train']['images']} / val {per['val']['images']} / "
        f"test {per['test']['images']}；test bird 框 {per['test']['bird_boxes']}")


def check_disk(rep, data_root: Path):
    try:
        t, u, f = shutil.disk_usage(data_root if data_root.exists() else ROOT)
        free = round(f / 2**30, 1)
        status = OK if free >= 20 else WARN
        rep["disk"] = {"status": status, "free_gb": free, "total_gb": round(t / 2**30, 1)}
        log(f"[{status}] 磁盘剩余 {free}GB / {round(t/2**30,1)}GB")
    except Exception as e:  # noqa: BLE001
        rep["disk"] = {"status": WARN, "error": str(e)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="环境与数据自检")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--out", default="preflight_report.json")
    args = ap.parse_args(argv)

    data_root = (ROOT / args.data_root).resolve() if not Path(args.data_root).is_absolute() \
        else Path(args.data_root)
    rep = {"root": str(ROOT)}
    log(f"== 项目根目录 {ROOT}")
    check_python(rep)
    check_torch(rep, args.allow_cpu)
    check_ultralytics(rep)
    check_disk(rep, data_root)
    check_dataset(rep, data_root)
    check_yaml_load(rep)

    bad = [k for k, v in rep.items() if isinstance(v, dict) and v.get("status") == BAD]
    rep["verdict"] = "FAIL" if bad else "PASS"
    write_json(ROOT / args.out, rep)
    log(f"== 结论：{rep['verdict']}" + (f"，问题项 {bad}" if bad else ""))
    log(f"→ {ROOT / args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
