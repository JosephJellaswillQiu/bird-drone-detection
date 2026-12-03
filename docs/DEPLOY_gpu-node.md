# gpu-node 部署实录

> 记录时间：2026-12-01。这份文件是 `实验环境` 一节的原始依据，写报告时直接引用这里的数字。

## 1. 机器

| 项 | 值 |
|---|---|
| 主机 | `gpu-node`（`192.0.2.10`），Ubuntu 20.04.6 LTS，内核 5.4.0-216 |
| CPU / 内存 | Intel Xeon Gold 5117 ×56 核 / 125 GB |
| GPU | 2 × RTX 3090（24 GB，sm_86）；**共用机器，只用 `CUDA_VISIBLE_DEVICES=0`** |
| 驱动 | 515.65.01 → 只支持到 **CUDA 11.8**，装不了 cu121/cu126 的轮子 |
| 磁盘 | `/dev/sdb` 32 T，剩余 24 T |
| 权限 | `student` 普通用户，**无 sudo** |
| 共用 | 16 个账号共用，长任务必须 `nohup`/`tmux` |

## 2. 项目隔离

项目根目录：`/home/student/birddrone_2026`

隔离手段：

1. **独立目录 + 标记文件**。目录里有 `.birddrone_project`，`scripts/deploy.ps1` 上传前会检查：
   目标目录非空又没有这个标记就中止，不会覆盖别人的项目。
2. **虚拟环境在项目内**（`.venv/`），不装系统包、不改 `~/.bashrc`、不碰别人的 conda 环境。
3. **数据与产物都在项目内**：`data/`、`runs/`、`logs/`、`results/`，都写进了 `.gitignore`。

## 3. 环境构建（关键：不要重装 torch）

服务器上已有 `jz` conda 环境（`/home/student/.conda/envs/jz`），里面有
**torch 2.6.0+cu118、torchvision 0.21.0+cu118、numpy、matplotlib、pandas**，CUDA 可用。
唯一缺的是 `ultralytics`。

所以用「继承 site-packages 的 venv」复用已有 torch，只补装 ultralytics：

```bash
cd ~/birddrone_2026
BASE_PYTHON=/home/student/.conda/envs/jz/bin/python \
SYSTEM_SITE_PACKAGES=1 SKIP_TORCH=1 \
PIP_INDEX=https://mirror.sjtu.edu.cn/pypi/web/simple \
bash scripts/setup_env.sh
```

这样省掉了 848 MB 的 torch 下载（服务器上 pip 走镜像约 0.5–1 MB/s）。

实测结果：

| 项 | 值 |
|---|---|
| Python | 3.10.22（venv 继承 jz） |
| torch | 2.6.0+cu118，`cuda_available=True` |
| ultralytics | 8.4.224 |
| 新增安装 | ultralytics、opencv-python 5.1.0、requests、polars、psutil 等（约 0.4 GB） |

## 4. 网络限制与对策（实测）

| 站点 | 实测 | 对策 |
|---|---|---|
| `pypi.org` | 间歇可达，速度慢 | `-i https://mirror.sjtu.edu.cn/pypi/web/simple` |
| `github.com` 下载 | **约 30 KB/s**（6 MB 权重下 3 分钟） | 权重改走 hf-mirror |
| `hf-mirror.com` | **1.35 MB/s** | 权重与数据集都走这里 |
| `download.pytorch.org` | 8 s 超时（本次不可用） | 复用已有 torch，不下 |
| `zenodo.org` | 可访问，但搜不到鸟/机数据集 | — |

权重获取：

```bash
bash scripts/fetch_weights.sh      # 优先 hf-mirror，失败回落 GitHub
```

实测：`yolov8n.pt` 6.3 MB、`yolov8s.pt` 22 MB、`yolo11n.pt` 5.4 MB 经 hf-mirror 秒下；
`rtdetr-l.pt`（66 MB）hf 上没有对应 repo，只能 GitHub 后台慢慢拉（E8 用，不阻塞主线）。

## 5. 踩过的坑（比官方文档多出来的三条）

1. **`.ps1` 必须存成 UTF-8 with BOM**。这台 Windows 是 PowerShell 5.1，无 BOM 的 UTF-8 会被
   按 GBK 解析，中文注释和引号一起嚼烂，脚本直接语法错误。
2. **PowerShell 里 `curl` 是 `Invoke-WebRequest` 的别名**，而且双引号字符串里的 `$(...)`
   会在**本地**求值。所以远端正则、`$(date)`、`awk '{print $9}'` 一律会被吃掉。
   对策：远端命令一律用**单引号**传；含 `$(...)` 或嵌套引号的逻辑写成 `.sh`/`.py` 传上去再执行。
3. **`printf "...\n..."` 经过 ssh 会丢反斜杠**，写出来的标记文件变成一行。
   对策：用 `echo a > f && echo b >> f` 这种不带转义的写法。

（`gpu-node.md` 里已有的三条坑同样复现：引号被吞、CRLF、`pkill` 自杀。）

## 6. 自检结论

`python tools/preflight.py --data-root data` 输出：

```
[OK] Python 3.10.22
[OK] GPU 0: NVIDIA GeForce RTX 3090  23.7GB  sm_8.6
[OK] GPU 1: NVIDIA GeForce RTX 3090  23.7GB  sm_8.6
[OK] torch 2.6.0+cu118  CUDA 11.8  cuDNN 90100
[OK] ultralytics 8.4.224
[OK] 磁盘剩余 23658.2GB / 32713.8GB
[OK ] P2 配置可加载：2.93M 参数，4 个检测尺度
== 结论：PASS
```

P2 配置（`configs/models/yolov8n-p2.yaml`）实测：

- 前向输出 `(1, 6, 34000)`，锚点数 34000 = 160²+80²+40²+20²，**4 个尺度都对**
- 推断 stride `[4.0, 8.0, 16.0, 32.0]`
- 参数 2.927 M；batch=1、640 输入、FP32 下 GPU 单帧 9.4 ms（约 107 FPS），显存峰值 0.05 GB
