# 鸟类与无人机干扰识别

《深度学习实践》大作业 · 基础题 1。目标检测（`drone` / `bird` 两类），在 mAP 之外单独
报告**虚警率 FAR**——对应题目里「干扰识别」的真实业务：不把鸟报成无人机。

设计文档见工作区上级目录的 `鸟类与无人机干扰识别_实验设计与文档大纲_v1.docx`，
本仓库是它的代码实现。

## 目录结构

```
birddrone/
├── configs/models/yolov8n-p2.yaml   P2 小目标检测头（实验 E3）
├── tools/                           数据管线（全部可在无 GPU 机器上跑）
│   ├── convert_to_yolo.py           COCO / VOC / YOLO → 统一格式
│   ├── dedup_and_split.py           感知哈希去重 + 按视频序列划分
│   ├── data_stats.py                统计与四联图
│   ├── make_birdonly.py             纯鸟子集（算 FAR 用）
│   ├── oversample_birds.py          含鸟图像过采样（E1）
│   ├── copypaste_small.py           小目标合成（E2）
│   └── preflight.py                 上服务器后的环境自检
├── src/
│   ├── train.py                     训练（Ultralytics 包装）
│   ├── eval_map.py                  mAP / 分类别 AP / 速度
│   └── eval_far.py                  虚警率曲线与工作点
├── scripts/
│   ├── setup_env.sh                 建 .venv 装依赖（不动系统环境）
│   ├── run_matrix.sh                批量跑实验，断点续跑
│   ├── deploy.ps1                   本机 → 服务器上传（带防冲突检查）
│   └── ssh_run.ps1                  在服务器项目目录里执行命令
├── tests/smoke_test.py              合成数据全链路自测（无需 GPU）
└── THIRD_PARTY.md                   第三方代码/权重/数据集引用声明
```

## 一、部署到服务器（独立目录，互不干扰）

本项目在服务器上的一切都收在自己的目录里：虚拟环境是 `.venv/`、数据是 `data/`、
训练产物是 `runs/`，不写 `~/.bashrc`、不装系统级包、不动别人的 conda 环境。

```powershell
# 在你本机（Windows）项目根目录执行
# Windows PowerShell 5.1 若报「禁止运行脚本」，就是执行策略拦的，加 -ExecutionPolicy Bypass 即可：
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Server 用户名@服务器IP -RemoteRoot "~/birddrone_2026"

# 装了 PowerShell 7+ 的话也可以：
pwsh scripts\deploy.ps1 -Server 用户名@服务器IP -RemoteRoot '~/birddrone_2026'

# 只看会做什么、不真的连服务器：
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Server x@y -DryRun
```

> 两个脚本都存成 **UTF-8 with BOM**。Windows PowerShell 5.1 会把无 BOM 的 UTF-8 当 GBK 解析，
> 中文注释和引号会被嚼烂导致语法错误——改这两个文件时请保持 BOM。

`deploy.ps1` 会先检查远端目录：**非空且没有 `.birddrone_project` 标记就中止**，所以不会
覆盖你之前放进去的别的项目。要换目录就改 `-RemoteRoot`。

服务器上首次准备：

```bash
ssh 用户名@服务器IP
cd ~/birddrone_2026
bash scripts/setup_env.sh          # 建 .venv 装 torch + ultralytics
source .venv/bin/activate
python tools/preflight.py --data-root data
```

`preflight.py` 会把 GPU 型号、torch/CUDA 版本、数据集规模、P2 配置能否加载一次报完，
并写成 `preflight_report.json`——文档「实验环境」一节直接引用它即可。

> CUDA 版本不匹配时：`TORCH_CUDA=cu118 bash scripts/setup_env.sh`（可选 cu118 / cu121 / cu124）。

## 二、数据准备

把四个来源解压到 `data/raw/<名字>/` 下，然后按实际格式转换。三条命令对应三种格式：

```bash
# 1) 已经是 YOLO 格式的（Roboflow 导出的通常就是）
python tools/convert_to_yolo.py --src-format yolo \
  --src data/raw/roboflow --images data/raw/roboflow/images \
  --labels data/raw/roboflow/labels --src-names bird,drone \
  --out data/stage/roboflow

# 2) COCO json 的（BirDrone 常见）
python tools/convert_to_yolo.py --src-format coco \
  --src data/raw/birddrone --images data/raw/birddrone/images \
  --ann data/raw/birddrone/annotations.json --out data/stage/birddrone

# 3) Pascal VOC 的
python tools/convert_to_yolo.py --src-format voc \
  --src data/raw/avss2021 --images data/raw/avss2021/JPEGImages \
  --ann data/raw/avss2021/Annotations --out data/stage/avss2021 \
  --seq-regex '^(?P<seq>.+?)_\d+$'
```

> `--src-names` 是**原始数据集**的类别顺序，不是我们的顺序。我们的顺序固定为
> `0: drone, 1: bird`，脚本会自动重映射，转完看一眼每个 stage 的 `index.csv` 对不对。

然后一次跑完剩下的步骤：

```bash
# 跨源去重 + 按序列划分（--stages 的顺序就是去重时的保留优先级）
python tools/dedup_and_split.py --data-root data \
  --stages data/stage/avss2021 data/stage/birddrone data/stage/roboflow \
  --dedup-threshold 4 --seed 0

python tools/data_stats.py --data-root data --plot     # 出四联图
python tools/make_birdonly.py --data-root data         # 纯鸟子集，算 FAR
python tools/oversample_birds.py --data-root data --factor 2   # E1 的数据
python tools/copypaste_small.py --data-root data --per-image 2 --seed 0  # E2 的数据
```

产物在 `data/processed/`：`meta.csv`、`splits/`、`data.yaml`、`report.json`、`stats/`。

**去重有个安全阀**：删除比例超过 25% 会直接中止。纯天空背景会让感知哈希大量碰撞，
真遇到就先把 `--dedup-threshold` 降到 2~3，或加 `--dedup-threshold -1` 跳过，别硬跑。

## 三、训练与实验

```bash
bash scripts/run_matrix.sh              # 跑 E0–E3、E5–E8
bash scripts/run_matrix.sh e0           # 只跑 E0
bash scripts/run_matrix.sh e0 e1 eval   # 跑完顺便评估
```

已有 `runs/<name>/weights/best.pt` 的实验会自动跳过，中断后重跑只补没跑的。
日志在 `logs/`，指标 JSON 在 `results/`。

| 编号 | 实验 | 状态 |
|---|---|---|
| E0 | YOLOv8n baseline, 640 | ✅ 就绪 |
| E1 | + 含鸟图像过采样 | ✅ 就绪 |
| E2 | + 小目标 copy-paste 合成 | ✅ 就绪 |
| E3 | + P2 检测头（batch 减半） | ✅ 配置就绪，先用 preflight 确认能加载 |
| E4 | + 二级复核（crop 分类器降虚警） | ⏳ 待实现 |
| E5 | 输入 1024 | ✅ 就绪 |
| E6 | YOLOv8s | ✅ 就绪 |
| E7 | YOLO11n | ✅ 就绪 |
| E8 | RT-DETR-l | ✅ 就绪 |
| E9 | Faster R-CNN (ResNet50-FPN) | ⏳ 待实现（需独立 torchvision 训练脚本） |
| E10 | SAHI 切片推理 | ⏳ 待实现（仅推理期） |

E3 的 P2 头在 640 输入下特征图是 160×160，显存和耗时都明显上升，所以脚本里 batch 自动
降到 8。如果 preflight 报 P2 配置 `BAD`，E3 就改成 `--imgsz 1024` 做小目标对照，主线不受影响。

## 四、评估

```bash
# mAP、分类别 AP、速度
python src/eval_map.py --weights runs/e0_baseline/weights/best.pt \
    --data data/processed/data.yaml --split test --name e0_test

# 虚警率（在纯鸟子集上）
python src/eval_far.py --weights runs/e0_baseline/weights/best.pt --name e0_far --plot
```

`eval_far.py` 输出 `results/<name>.csv`（阈值 → FAR、鸟检出率）和 `_summary.json`
（含 95% 置信区间与工作点）。**工作点取的是满足 FAR 约束的最低阈值**——阈值再往上抬
FAR 确实还会降，但鸟也就全漏了，那不是可用的工作点。

没有 GPU 也能复算：`--preds preds.jsonl` 直接读离线预测。

## 五、本地自测（不需要 GPU）

```bash
python tests/smoke_test.py
```

它会合成 35 张小图（含 3 张人为的近重复），把转换 → 去重 → 划分 → 统计 → 纯鸟子集 →
copy-paste → FAR 计算整条链路跑一遍并断言结果。改完任何数据工具都应该先跑它。

## 六、还没做的

- **E4 二级复核**：检测框裁剪 → MobileNetV3 二分类 → 分数融合。属于第二阶段，等 E0–E3 出数再上。
- **E9 Faster R-CNN**：Ultralytics 不支持，需要单独写 torchvision 训练循环。
- **E10 SAHI**：装 `sahi` 后只改推理，不改训练，性价比最高，时间紧就优先补这个。

## 七、约定

- 类别顺序固定 `0: drone, 1: bird`，全仓库唯一真源是 `tools/_common.py` 的 `CLASSES`。
- CSV 里的路径一律是相对 `data/` 的 POSIX 路径，仓库从 Windows 拷到 Linux 不用改。
- `data.yaml` 里的 `path` 是**生成时的绝对路径**，换机器后重新跑一次
  `dedup_and_split.py`（或手动改一行）即可。
- 引用与许可见 `THIRD_PARTY.md`。Ultralytics 是 AGPL-3.0，文档里必须写明来源。
