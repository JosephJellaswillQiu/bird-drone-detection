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

| 数据集 | 用途 | 来源 | 备注 |
|---|---|---|---|
| Drone-vs-Bird Detection Challenge (AVSS 2021) | 主训练/测试 | 挑战赛官方发布 | 视频序列，可按序列划分 |
| BirDrone | 补充（含鸟框） | IEEE DataPort, DOI 10.21227/ettb-0w28 | 2,617 无人机 / 353 鸟，类别极不平衡 |
| Bird vs Drone (Kaggle) | 分类支线、鸟类裁剪源 | Kaggle | 图像级标签，无框 |
| Roboflow Universe「bird or drone」系列 | 补充 | universe.roboflow.com | 逐项目核对许可，多为 CC BY 4.0 |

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
