# 第三方代码、权重与数据集声明

本仓库的代码为自主实现，但构建在以下第三方成果之上。按课程要求（「引用他人代码需明确
标注来源并说明修改部分」），逐项列明。写最终文档时请把本文件内容整理进「附录」一节。

## 1. 框架与预训练权重

| 名称 | 用途 | 许可 | 修改说明 |
|---|---|---|---|
| Ultralytics YOLO | 检测框架，`src/train.py` / `src/eval_map.py` 调用其 YOLO 接口 | **AGPL-3.0** | 仅调用其 Python API 与训练/验证流程，未修改其源码。`configs/models/yolov8n-p2.yaml` 基于官方 `yolov8n.yaml` 改写 head 部分（增加 P2 分支与第 4 个检测尺度），属于本项目改动 |
| COCO 预训练权重 `yolov8n.pt` / `yolov8s.pt` / `yolo11n.pt` / `rtdetr-l.pt` | 迁移学习初始化 | 随 Ultralytics 发布 | 直接使用，未修改 |

> AGPL-3.0 说明：课程作业属于非商业用途，但**必须在文档与仓库中标注**来源与版本（见下）。
> 若后续需要商用，应替换为 Apache-2.0 许可的模型（如 YOLOX、RT-DETR 官方实现）。

引用格式建议：
> Ultralytics (2026). Ultralytics YOLO (Version 8.x) [Software]. https://github.com/ultralytics/ultralytics

## 2. 数据集

实际使用（也是唯一使用的）数据集：

| 数据集 | 用途 | 来源 | 许可 | 备注 |
|---|---|---|---|---|
| Bird vs Drone | 全部训练/验证/测试 | Kaggle，作者 stealthknight | **MIT** | 20,925 张 640×640，文件名前缀编码类别（BT/DT/BTR/DTR/BV/DV），标注混用检测框与分割多边形 |

引用格式建议：
> stealthknight (2025). Bird vs Drone [Dataset]. Kaggle. https://www.kaggle.com/datasets/stealthknight/bird-vs-drone

评估过但**最终未使用**的数据集，一并记录以便追溯：

| 数据集 | 未使用的原因 |
|---|---|
| Drone-vs-Bird Detection Challenge (AVSS 2021) | 数据经 Google Drive 分发，实验所在机器无法访问该站 |
| BirDrone (IEEE DataPort) | 需提交申请表单后人工审批，时间上不可行 |
| Roboflow Universe 系列 | 需要账号与 API Key；且各项目类别定义不统一 |
| Kaggle 上若干 drone/bird 数据集 | 多为图像级分类标签，缺少检测框 |

**数据不随仓库分发**。仓库只包含下载、转换与审计脚本，数据集由使用者自行获取并遵守各自的许可协议。
本项目对数据集的改动（标注格式统一、类别重映射、去重、重新划分）均记录在 README 与 `data/processed/report.json` 中。

**数据不随仓库分发**。仓库只包含下载与转换脚本，数据集由使用者自行获取并遵守各自的许可协议。

## 3. 自研模块说明（用于回应「是否抄袭」的质询）

以下为本项目自行实现，未参考他人代码：

- `tools/_common.py`：YOLO 标签读写、清单 CSV 约定
- `tools/convert_to_yolo.py`：COCO/VOC/YOLO 三种格式统一
- `tools/dedup_and_split.py`：基于 DCT 低频的 64 位感知哈希、汉明距离并查集分组、
  尺寸/长宽比约束、按视频序列的贪心划分
- `tools/oversample_birds.py`、`tools/make_birdonly.py`、`tools/copypaste_small.py`
- `src/eval_far.py`：虚警率定义、阈值扫描、工作点选择（取满足 FAR 约束的最低阈值）

参考了通用做法但为独立实现的部分（如需在文档中说明）：
- 感知哈希（pHash）的 DCT 取低频 + 中位数二值化思路来自经典图像检索文献
- copy-paste 数据增强思路来自 Simple Copy-Paste（Ghiasi et al., CVPR 2021）
- 类别不平衡的过采样为常规做法

## 4. 版本记录

部署到服务器后，请执行并把输出贴到文档「实验环境」一节：

```bash
python -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__)"
nvidia-smi
```
