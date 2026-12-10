# 迁移到 GPU 服务器 · 操作指南

本目录是"一键上云"工具包：把本地跑通的实验搬到 GPU 服务器（A10 / V100）继续跑。

---

## 一、要传哪些东西

| 内容 | 本地路径 | 大小 | 说明 |
|---|---|---|---|
| 数据图 | `data/DUO/images/` | 3.0G | 必传 |
| 数据标签 | `data/DUO/labels/` | 15M | 必传 |
| 数据配置 | `data/duo.yaml` | 1K | 必传（含硬编码路径，setup.sh 会自动改） |
| 源码 | `src/` | 小 | 必传（模型 yaml + 训练脚本） |
| 预训练权重 | `yolov8s.pt`、`yolov8n.pt` | 29M | 必传 |
| 本工具包 | `server/` | 小 | 必传（补丁 + 脚本） |
| 结果记录 | `results/` | 小 | 可选，需续写 ablation.csv 才传 |

**⚠️ 一定不要传这些（否则白传 8.5G+）：**
- `data/DUO_modelscope/`（8.5G，ModelScope 原始格式，训练用不到）
- `data/__MACOSX/`、`data/DUO/.DS_Store`
- `data/DUO/annotations/`（COCO json，训练阶段用不到，可传可不传，仅 14M）
- `runs/`（本地训练中间产物，占空间大且无用）

---

## 二、上传（本地 git bash 执行）

假设服务器用户 `root`、IP 为 `YOUR_IP`，项目放到服务器的 `/root/yolov8_underwater_detection`。

### 方式 A：rsync（推荐，支持断点续传）

```bash
# 先在服务器建目录
ssh root@YOUR_IP "mkdir -p /root/yolov8_underwater_detection/data"

# 只同步必要文件
rsync -avP data/duo.yaml                   root@YOUR_IP:/root/yolov8_underwater_detection/data/
rsync -avP data/DUO/images                 root@YOUR_IP:/root/yolov8_underwater_detection/data/DUO/
rsync -avP data/DUO/labels                 root@YOUR_IP:/root/yolov8_underwater_detection/data/DUO/
rsync -avP src/                            root@YOUR_IP:/root/yolov8_underwater_detection/
rsync -avP server/                         root@YOUR_IP:/root/yolov8_underwater_detection/
rsync -avP yolov8s.pt yolov8n.pt           root@YOUR_IP:/root/yolov8_underwater_detection/
rsync -avP results/                        root@YOUR_IP:/root/yolov8_underwater_detection/   # 可选
```

### 方式 B：scp（服务器没装 rsync 时）

```bash
ssh root@YOUR_IP "mkdir -p /root/yolov8_underwater_detection/data/DUO"
scp -r data/duo.yaml data/DUO/images data/DUO/labels src server yolov8s.pt yolov8n.pt \
    root@YOUR_IP:/root/yolov8_underwater_detection/
```

> 用平台网页上传/网盘中转也可以，只要最终目录结构保持 `data/DUO/{images,labels}`、`src/`、`server/`、`yolov8*.pt` 即可。

---

## 三、服务器上配置（一次即可）

```bash
ssh root@YOUR_IP
cd /root/yolov8_underwater_detection
bash server/setup.sh
```

`setup.sh` 会自动完成：
1. 安装 `ultralytics==8.4.228`（阿里云镜像，版本与本地一致，**不会动你镜像自带的 torch 2.3.1+cu121**）
2. 把自定义模块（SPDConv / BiFPN_Concat / RAB / CARAFE）覆盖进 ultralytics 源码并完成注册
3. 把 `data/duo.yaml` 和 `src/tools/*.py` 里的 Windows 路径替换成 Linux 路径
4. 验证 CUDA + 模块导入

---

## 四、冒烟测试（训练前必跑，约 10 秒）

```bash
python server/smoke_test.py
```

看到 `冒烟测试全部通过` 即说明环境 OK。若报 `CUDA 不可用`，检查镜像 GPU 驱动。

---

## 五、正式训练

```bash
# 继续级联实验：SPDConv + BiFPN（与本地基线/SPDConv 同配置，保证可比性）
python src/tools/train_spd_bifpn.py
```

**关于 batch 的提醒（重要）：**
本地基线（YOLOv8s 85.92%）和 SPDConv（85.53%）都是在 **batch=16** 下跑的。
为了保证消融实验公平可比，**服务器上也保持 batch=16**，不要因为显存富余就擅自改成 32——
否则 BiFPN 的结果和 SPDConv 不在同一口径，级联收益就说不清了。

如果只是想快速验证"能不能跑通/大概多少分"，可以用 `train_smoke.py` 之类先跑 1~2 个 epoch。

---

## 六、训练完成后回传

```bash
# 从服务器拉回结果（本地 git bash 执行）
rsync -avP root@YOUR_IP:/root/yolov8_underwater_detection/runs/exp4_spd_bifpn_yolov8s ./runs/
rsync -avP root@YOUR_IP:/root/yolov8_underwater_detection/results/ablation.csv ./results/
```
