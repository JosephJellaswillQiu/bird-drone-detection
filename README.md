# 鸟类与无人机干扰识别

《深度学习实践》大作业 · 基础题 1 的实现。

低空安防场景里，雷达与无线电侦测分不清鸟和无人机。视觉模块的价值不在于「发现目标」，
而在于**不把鸟报成无人机**。因此本项目把任务做为目标检测（`drone` / `bird` 两类），
并在常规 mAP 之外单独定义了**图像级虚警率 FAR**，围绕它做评测。

## 结果

在 1,863 张真实测试图上（全部为去重后的独立图像）：

| 实验 | 说明 | mAP@0.5 | mAP@0.5:0.95 | AP_drone | AP_bird | FAR |
|---|---|---|---|---|---|---|
| **E0** | YOLOv8n, 640（基线） | 0.9643 | 0.8038 | 0.701 | 0.906 | **0.26%** |
| E1 | + 含鸟图像过采样 | 0.9639 | 0.8057 | 0.691 | 0.921 | 0.26% |
| E3 | + P2 检测头（stride 4） | 0.9525 | 0.7694 | 0.667 | 0.872 | 1.43% |
| E5 | 输入 1024 | 0.9595 | 0.7974 | 0.693 | 0.901 | 0.39% |
| **E6** | YOLOv8s | **0.9695** | **0.8272** | **0.729** | **0.925** | 0.39% |

> FAR 在 769 张纯鸟图像上统计，阈值取 0.05（95% 置信区间 ±0.36 个百分点）。

**四组改进里有三组是负结果。** 这不是调参没调好：数据集的目标尺度偏大（归一化边长中位数约 0.33），
边长小于 32 像素的目标只有 28 个、占全部标注的 0.5%，任何针对小目标的结构改进都缺少发挥空间。
唯一稳定的提升来自模型容量。这个结论本身比刷高零点几个点更有信息量，详细分析见报告第 6 章。

推理延迟（RTX 3090，batch=1，仅计前向）：

| 后端 | 均值 | FPS |
|---|---|---|
| PyTorch GPU FP32 | 7.90 ms | 126.5 |
| PyTorch GPU FP16 | 8.87 ms | 112.7 |
| ONNX Runtime CPU | 48.60 ms | 20.6 |

FP16 反而比 FP32 慢——模型只有 3.13 M 参数，类型转换开销盖过了算力收益。

## 目录结构

```
birddrone/
├── configs/models/yolov8n-p2.yaml   P2 小目标检测头（实验 E3）
├── tools/                           数据管线，全部可在无 GPU 机器上跑
│   ├── convert_to_yolo.py           COCO / VOC / YOLO → 统一格式
│   ├── dedup_and_split.py           感知哈希去重 + 按序列划分
│   ├── data_stats.py                统计与四联图
│   ├── make_birdonly.py             纯鸟子集（算 FAR 用）
│   ├── oversample_birds.py          含鸟图像过采样（E1）
│   ├── copypaste_small.py           小目标合成
│   ├── collect_results.py           汇总 results/*.json 成一张表
│   ├── draw_model_diagram.py        画模型结构示意图
│   ├── scan_secrets.py              扫描仓库里的敏感信息
│   └── preflight.py                 环境自检
├── src/
│   ├── train.py                     训练（Ultralytics 包装）
│   ├── eval_map.py                  mAP / 分类别 AP / 速度
│   ├── eval_far.py                  虚警率曲线与工作点
│   ├── find_failures.py             失败案例挖掘
│   └── export_onnx.py               ONNX 导出与三档测速
├── scripts/                         环境安装、批量实验、数据导入
├── tests/smoke_test.py              合成数据全链路自测（无需 GPU）
└── docs/DEPLOY_gpu-node.md          某台 GPU 服务器的部署实录
```

## 快速开始

### 1. 环境

不碰系统 Python，全部装在项目内的 `.venv`：

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
python tools/preflight.py --data-root data
```

`preflight.py` 会一次性报出 GPU 型号、torch/CUDA 版本、数据集规模、P2 配置能否加载，
并写成 `preflight_report.json`。

若机器上已有可用的 torch，可以复用它、只补装 ultralytics（省掉 848 MB 下载）：

```bash
BASE_PYTHON=/path/to/env/bin/python SYSTEM_SITE_PACKAGES=1 SKIP_TORCH=1 \
PIP_INDEX=https://mirror.sjtu.edu.cn/pypi/web/simple bash scripts/setup_env.sh
```

### 2. 数据

使用 Kaggle 公开数据集 [Bird vs Drone](https://www.kaggle.com/datasets/stealthknight/bird-vs-drone)
（20,925 张 640×640，MIT 许可）。下载后放到 `data/raw/kaggle_bvbd.zip`，然后：

```bash
bash scripts/import_bvbd.sh
```

这一个脚本会解压、转换三个官方划分、去重、重新划分、出统计图、构造纯鸟子集与过采样清单。

**这份数据的标注有三处坑，脚本里都处理了**：

1. **类别下标不可信** —— 几乎所有标注行的类别都是 0，类别实际由文件名前缀编码
   （`BT`/`DTR`/`BV`… 中 B 开头是鸟、D 开头是无人机）。转换时用 `--class-from-prefix B:bird,D:drone`。
2. **检测框与分割多边形混用** —— 11,604 个文件里两种格式混在同一文件，共 20,952 个标注中
   近四成是多边形。`read_yolo_label()` 兼容两种，多边形取外接矩形。
3. **文件名含空格与括号**（`BT (1).jpg`）—— Ultralytics 读 `.txt` 清单时按空白切分会切错，
   转换阶段统一下划线化。

### 3. 数据泄漏审计

**这是数据处理中最值得记的一点。** 按官方划分直接训练时测试集有 889 张，用感知哈希去重后只剩
**67 张**；单独对 valid+test 去重，2,623 张删掉 2,301 张（**87.7%**）。这两批是从视频抽的帧，
同一画面反复出现。在这批数据上报 mAP 会显著高估，很多公开结果偏高的原因可能就在这。

本项目不沿用官方划分，改为全量去重（删 11.0%）后按 8:1:1 重切：

| 阶段 | 图像数 | drone 框 | bird 框 |
|---|---|---|---|
| 原始导入 | 20,929 | 41,793 | 24,832 |
| 去重后 | 18,628 | — | — |
| train | 14,902 | 28,395 | 19,117 |
| val | 1,863 | 3,503 | 2,392 |
| test | 1,863 | 3,474 | 2,425 |
| 纯鸟子集 | 769 | 0 | 2,425 |

### 4. 训练与评估

```bash
# 单个实验
python src/train.py --data data/processed/data.yaml --model yolov8n.pt \
    --imgsz 640 --batch 16 --epochs 100 --name e0_bvbd

# 批量（已完成的会自动跳过）
bash scripts/run_matrix.sh e0 e1 eval

# 评估：mAP + 虚警率
python src/eval_map.py --weights runs/e0_bvbd/weights/best.pt \
    --data data/processed/data.yaml --split test --name e0_test --no-plots
python src/eval_far.py --weights runs/e0_bvbd/weights/best.pt --name e0_far --plot

# 汇总所有结果为一张表
python tools/collect_results.py --md results/table.md
```

`eval_far.py` 输出阈值扫描曲线与工作点。**工作点取满足 FAR 约束的最低阈值**——
阈值再往上抬 FAR 确实还会降，但鸟也就全漏了，那不是可用的工作点。

没有 GPU 也能复算：`--preds preds.jsonl` 直接读离线预测。

### 5. 本地自测

```bash
python tests/smoke_test.py
```

合成 35 张小图（含 3 张人为的近重复），把转换 → 去重 → 划分 → 统计 → 纯鸟子集 →
copy-paste → FAR 计算整条链路跑一遍并断言结果。改完任何数据工具都应先跑它。

## 未完成的工作

这三项在计划里、但最终没有做，原因写在这里：

- **E4 二级复核**（检测框裁剪 → MobileNetV3 二分类 → 分数融合）：设计初衷是降虚警，
  但基线 FAR 已经只有 0.26%、测试集上按 0.25 阈值筛出的虚警图像数为 0，没有优化空间。
- **E9 Faster R-CNN**：需要单独写 torchvision 训练循环。在 E3/E5 两组「结构改进无效」的
  结果出来后，再补一个两阶段基线对结论的增量有限，优先级被排到最后。
- **E10 SAHI 切片推理**：针对小目标。同样受制于小目标样本只占 0.5%，预期收益很低。

如果换到真实空域视频数据（目标只有几十像素），这三项的价值会显著上升，届时应当补做。

## 约定

- 类别顺序固定 `0: drone`、`1: bird`，唯一真源是 `tools/_common.py` 的 `CLASSES`。
- `meta.csv` 里的路径是相对 `data/` 的 POSIX 路径（可移植）；而 `splits/*.txt` 里必须是
  **绝对路径**——Ultralytics 读清单文件时按原样使用，不会拼接 `data.yaml` 里的 `path`。
- 引用与许可见 `THIRD_PARTY.md`。Ultralytics 采用 AGPL-3.0，本项目仅调用其接口、未改源码；
  模型配置文件的 head 部分为本项目改写。
