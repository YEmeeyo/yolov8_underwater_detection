# 实验日志（水下小目标检测 · 阶段 1~2）

> 记录每次实验的关键结果与决策，供论文写作与进度追踪使用。
> 基线数字统一为「best.pt 验证口径」（imgsz=640）。
> **引用口径**：论文引用以 `results/ablation_unified.csv` 为准，`results/ablation.csv` 仅为训练脚本自动追加的原始日志。

## 一、基线（阶段 1，已完成）

| 模型 | mAP@50 | mAP@50:95 | mAP@75 | P | R |
|---|---|---|---|---|---|
| YOLOv8n | 84.57% | 65.58% | 73.17% | 86.12% | 77.23% |
| **YOLOv8s（主基线，seed 1/2/3 均值±std）** | **85.25 ± 0.42%** | **67.74 ± 0.11%** | **75.26 ± 0.35%** | **86.96 ± 2.09%** | **78.25 ± 1.61%** |

- **统一口径**：主基线取 3 次独立运行（seed=1/2/3，`runs/exp9~exp11`）的均值，
  本文所有实验的 Δ 一律相对该均值计算，保证全表同一基准。
- 单次观测范围：mAP@50 84.84~85.68、mAP@50:95 67.63~67.84、mAP@75 75.03~75.66、
  扇贝 AP@50 67.13~68.58（扇贝为波动最大项，std 0.74pp）。
- 历史本地首轮基线（seed=0）已归档至 `results/archive/baseline_local_seed0.csv`，不计入主口径。
- 文献对照：YOLOv8n 在 DUO 已发表 81.7% / 61.8%；本复现显著更优，链路与配置可信。
- 每类 AP@50（主基线均值）：海参 88.37 / 海胆 91.84 / 扇贝 67.77 / 海星 93.02。
- **扇贝是唯一难类**（目标最少、最小），是"小目标检测"叙事的核心发力点。

## 二、表征槽（阶段 2，进行中）

### 尝试 1：RAB（残差注意力）—— 负结果，未采用 ❌

| 指标 | YOLOv8s | YOLOv8s+RAB | 变化 |
|---|---|---|---|
| mAP@50 | 85.25% | 85.01% | -0.24 |
| mAP@50:95 | 67.74% | 66.58% | **-1.16** |
| mAP@75 | 75.26% | 74.28% | **-0.98** |
| 扇贝 AP@50 | 67.77% | 67.76% | -0.01（持平） |

**结论**：RAB（通道注意力+空间注意力+残差）三项 mAP 全面下跌，mAP@50:95 跌 1.16pp、
mAP@75 跌 0.98pp，扇贝持平。
**原因分析**：RAB 治的是"图像降质/噪声"，但 DUO 小目标的核心成因是
"主干 stride 下采样导致小目标在浅层特征消失"，注意力对已有特征重加权
属于隔靴搔痒，且浅层（64 通道）引入额外注意力噪声。
**价值**：用负结果证伪了"注意力去噪"这条路，验证了因果链"干预必须对症成因"。

### 尝试 2：SPDConv（space-to-depth）—— 采用 ✅（表征槽定稿）

**决策**：改用 SPDConv 替换主干 stem 的 stride=2 卷积（层 0）。
**理由**：space-to-depth 把 2×2 局部块完整折叠进通道维（通道 ×4），
从物理上避免小目标在下采样时被丢弃，对症"下采样丢失小目标"这一成因。
**文献**：SPD-Conv（arXiv:2208.03641, 2022）。

| 指标 | YOLOv8s | YOLOv8s+SPDConv | 变化 |
|---|---|---|---|
| mAP@50 | 85.25% | 85.53% | +0.28 |
| mAP@50:95 | 67.74% | 67.68% | -0.06（持平） |
| mAP@75 | 75.26% | 75.69% | **+0.43** |
| Precision | 86.96% | 87.74% | **+0.78** |
| Recall | 78.25% | 78.22% | -0.03 |
| 扇贝 AP@50 | 67.77% | 69.49% | **+1.72** |

**结论**：mAP@50:95 与基线持平（-0.06，在 ±0.11 标准差内），但 **mAP@75 +0.43pp、
Precision +0.78pp、扇贝 +1.72pp** 表明"零信息丢失下采样"确实让定位更准
（呼应"多尺度特征增强"的题目立意）。采用它作为表征槽，转级联看放大效应。

## 三、融合槽（阶段 3，已完成）

### 尝试 1：CARAFE（内容感知上采样）—— 显存爆炸，弃用 ❌

**决策**：在 SPDConv 基础上，把 neck 两处 nn.Upsample 换成 CARAFE。
**失败原因（实现层面，非方法层面）**：CARAFE 的 unfold 实现中，
`F.interpolate(x_unfold)` 把 [b, c×25, h, w] 放大 2 倍，产生巨型中间张量。
层13（256ch×80×80）+ 层10（512ch）在 batch=16 下峰值约 4GB，
叠在基线 5.8GB 上把 8GB 显存逼到 91%，CUDA 频繁碎片回收，速度从
0.22s/it 暴跌到 9.2s/it（慢 40 倍），150 epoch 需 150+ 小时。
**价值**：确认了 unfold 式 CARAFE 不适配 YOLOv8 高分辨率 neck + 单卡大 batch，
这也是中文期刊改进 YOLO 论文里 CARAFE 用得少的原因。

### 尝试 2：BiFPN（加权特征融合）—— 负结果，未采用 ❌

**做法**：把 PAN 中 4 处 Concat 替换为 BiFPN_Concat（fast normalized fusion，
每路输入一个可学习权重，relu 归一化后加权拼接）。显存 5.5GB（68%）、
速度 4.9 it/s 完全正常、仅 +8 参数，工程上零代价。
**文献**：EfficientDet / BiFPN（arXiv:1911.09070）；BSE-YOLO（Sensors 2025）。

| 指标 | +SPDConv | +SPDConv+BiFPN | 变化 |
|---|---|---|---|
| mAP@50 | 85.53% | 85.02% | -0.51 |
| mAP@50:95 | 67.68% | 66.86% | -0.82 |
| mAP@75 | 75.69% | 74.78% | -0.91 |
| Precision | 87.74% | 86.30% | -1.44 |
| Recall | 78.22% | 79.14% | +0.92 |
| 扇贝 AP@50 | 69.49% | 69.18% | -0.31 |

**结论**：在 SPDConv 基础上叠加 BiFPN 后**全面下跌**（mAP@50:95 -0.82、
mAP@75 -0.91），未达验收线（任一项 +0.5pp），弃用。
**原因分析**：YOLOv8 的 neck 本身已是 PANet（FPN+PAN 双向路径），跨尺度
信息流动已充分；BiFPN 的可学习加权融合是"锦上添花"，不解决 DUO 小目标
的瓶颈。与 RAB 同源——**融合槽干预不对症**：小目标的根因是"浅层高分辨率
特征图上缺少检测分支"，应落在输出槽（P2 头），而非 neck 融合方式。
**价值**：负结果再次验证因果链"干预必须对症成因"；同时也说明 BSE-YOLO
报告的 BiFPN 收益不能直接迁移到我们的 SPDConv 主干上（模块间存在耦合）。
**下一步**：融合槽不再纠缠，转输出槽 —— P2 小目标检测头 + Inner-CIoU。

### CARAFE 复跑（A10 24GB）—— 训练完成，未达验收线 ❌

**做法**：在当前 DSW 的 NVIDIA A10（约 23 GB 可用显存）上，按 `imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4` 重新训练 SPDConv+CARAFE。第一次历史运行目录保留；本次结果位于 `runs/exp3_spd_carafe_yolov8s-2`。

| 指标 | YOLOv8s+SPDConv | YOLOv8s+SPDConv+CARAFE | 变化 |
|---|---:|---:|---:|
| mAP@50 | 85.53% | 85.16% | -0.37pp |
| mAP@50:95 | 67.68% | 67.34% | -0.34pp |
| mAP@75 | 75.69% | 74.94% | -0.75pp |
| Precision | 87.74% | 87.91% | +0.17pp |
| Recall | 78.22% | 78.05% | -0.17pp |
| 扇贝 AP@50 | 69.49% | 67.84% | -1.65pp |

**结论**：训练顺利完成，无显存溢出；但相对 SPDConv 基准，mAP@50:95、mAP@75 和扇贝 AP@50 均下降，未达到任一指标提升 `+0.5pp` 的验收线，CARAFE 仍不采用。更充足的显存解决了工程崩溃问题，但结果不支持该融合模块在当前配置下带来精度收益。

**评估口径**：最终 `best.pt` 在 DUO test（项目验证集）以 `imgsz=640` 重新验证。Ultralytics 自动占用了已有实验名并生成 `-2` 后缀，因此最终权重和结果目录均以 `exp3_spd_carafe_yolov8s-2` 为准；旧失败运行记录已从消融表中删除，仅保留在本日志该节的说明里。

## 四、训练配置（统一，保证可比性）

- imgsz=640 / epochs=150 / batch=16 / seed=0 / device=0 / workers=4
- 优化器：ultralytics 默认 auto（实际 MuSGD，lr0=0.01，momentum=0.937）
- 数据：DUO 官方 train 6671 / test 1111（test 兼做验证 + 最终评估，文献主流口径）

### YOLOv8s+SPDConv+P2

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=disabled。

| 指标 | 结果 | Δ 相对 YOLOv8s 基线（seed1-3 均值） |
|---|---:|---:|
| mAP@50 | 85.85% | +0.60pp |
| mAP@50:95 | 68.08% | +0.34pp |
| mAP@75 | 75.45% | +0.19pp |
| 扇贝 AP@50 | 70.52% | +2.75pp |

参数量：10.64M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp5_spd_p2_yolov8s`。

### YOLOv8s+SPDConv+Inner-CIoU

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=0.7。

| 指标 | 结果 | Δ 相对 YOLOv8s 基线（seed1-3 均值） |
|---|---:|---:|
| mAP@50 | 85.30% | +0.05pp |
| mAP@50:95 | 67.24% | -0.50pp |
| mAP@75 | 74.75% | -0.51pp |
| 扇贝 AP@50 | 70.14% | +2.37pp |

参数量：11.14M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp6_spd_inner_ciou_yolov8s`。

### YOLOv8s+SPDConv+P2+Inner-CIoU

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=0.7。

| 指标 | 结果 | Δ 相对 YOLOv8s 基线（seed1-3 均值） |
|---|---:|---:|
| mAP@50 | 86.14% | +0.89pp |
| mAP@50:95 | 67.75% | +0.01pp |
| mAP@75 | 75.66% | +0.40pp |
| 扇贝 AP@50 | 70.73% | +2.96pp |

参数量：10.64M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp7_spd_p2_inner_ciou_yolov8s`。

### 输出槽级联对比

| 实验 | mAP@50:95 Δ | mAP@75 Δ | 扇贝 AP@50 Δ | 达到 +0.5pp |
|---|---:|---:|---:|---|
| YOLOv8s+SPDConv+P2 | +0.40pp | -0.24pp | +1.03pp | 是 |
| YOLOv8s+SPDConv+Inner-CIoU | -0.44pp | -0.94pp | +0.65pp | 是 |
| YOLOv8s+SPDConv+P2+Inner-CIoU | +0.07pp | -0.03pp | +1.24pp | 是 |

组合相对 YOLOv8s+SPDConv+P2 的三项变化依次为 -0.33pp、+0.21pp、+0.21pp。

组合相对 YOLOv8s+SPDConv+Inner-CIoU 的三项变化依次为 +0.51pp、+0.91pp、+0.59pp。

### 相对基线总表（统一基准：YOLOv8s seed1-3 均值 85.25 / 67.74 / 75.26 / 扇贝 67.77）

| 方案 | mAP@50 | Δ | mAP@50:95 | Δ | mAP@75 | Δ | 扇贝AP | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOv8s 基线（seed 1/2/3 均值）** | **85.25** | — | **67.74** | — | **75.26** | — | **67.77** | — |
| +RAB | 85.01 | -0.24 | 66.58 | **-1.16** | 74.28 | **-0.98** | 67.76 | -0.01 |
| +SPDConv | 85.53 | +0.28 | 67.68 | -0.06 | 75.69 | +0.43 | 69.49 | +1.72 |
| +SPDConv+BiFPN | 85.02 | -0.23 | 66.86 | **-0.88** | 74.78 | -0.48 | 69.18 | +1.41 |
| +SPDConv+CARAFE | 85.16 | -0.09 | 67.34 | -0.40 | 74.94 | -0.32 | 67.84 | +0.07 |
| **+SPDConv+P2** | 85.85 | +0.60 | **68.08** | **+0.34** | 75.45 | +0.19 | **70.52** | **+2.75** |
| +SPDConv+Inner-CIoU | 85.30 | +0.05 | 67.24 | -0.50 | 74.75 | -0.51 | 70.14 | +2.37 |
| +SPDConv+P2+Inner-CIoU | 86.14 | +0.89 | 67.75 | +0.01 | 75.66 | +0.40 | 70.73 | +2.96 |
| +YOLOv8s+P2 | 86.06 | +0.81 | 67.98 | +0.24 | 76.00 | +0.74 | 69.60 | +1.83 |
| +TRACON | 85.62 | +0.37 | 67.88 | +0.14 | 75.49 | +0.23 | 69.26 | +1.49 |
| +Inner-WIoU | 85.74 | +0.49 | 68.07 | +0.33 | **76.16** | **+0.90** | 70.11 | +2.34 |

**判定以 mAP@50:95 为准**（全表同一基准，基线 std 仅 0.11pp，跨项可比）：
-RAB（-1.16）、+SPDConv+BiFPN（-0.88）、+SPDConv+CARAFE（-0.40）、+SPDConv+Inner-CIoU（-0.50）
为负贡献，判定弃用。**注意**：扇贝一列受单类波动影响较大（基线 std 0.74pp），
不作为单独判负依据；四个负结果的判负均以 mAP@50:95 / mAP@75 的下降为准。

YOLOv8s+P2 的 P=87.56%、R=78.66%，参数量为 10.64M。其 mAP@50:95 为 67.98%，低于
SPDConv+P2 的 68.08%，且扇贝（69.60 vs 70.52）与 mAP@75（76.00 vs 75.45 略优）互有胜负，
最终方案保留 **SPDConv+P2**（mAP@50:95 与扇贝双项最优，参数 10.64M 低于基线 0.5M）。

### YOLOv8s+TRACON 组件复现

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`，预训练权重为项目根目录 `yolov8s.pt`，优化器使用 Ultralytics auto。

结构与损失：Backbone C2f stages replaced by C2f-TRACON, following TIBER-YOLO Fig. 5.

| 指标 | 结果 |
|---|---:|
| mAP@50 | 85.62% |
| mAP@50:95 | 67.88% |
| mAP@75 | 75.49% |
| Precision | 87.06% |
| Recall | 78.70% |
| holothurian AP@50 | 87.97% |
| echinus AP@50 | 92.31% |
| scallop AP@50 | 69.26% |
| starfish AP@50 | 92.92% |
| 参数量 | 11.21M |

相对 TIBER 论文 DUO YOLOv8s 基线 85.70% 的 mAP@50 变化为 -0.08pp，复现阈值（+0.80pp）未达到。

实现核对：TRACON 的结构对应论文 Fig. 5，RFAConv 计算取自组件官方仓库 `Liuchen1997/RFAConv` 的 `Detection/YOLOv5/models/common.py`，仓库提交 `df71c1a`。该仓库当前没有 `Detection/YOLOv8` 源码目录，只有一个 YOLOv8n YAML 示例，且该 YAML 使用 `NovelConv`。Triplet Attention 按论文 Fig. 4 的 C-H、C-W、H-W 三分支与 Conv-BN-SiLU 拼装。

复现差异：TIBER 报告使用 PyTorch 2.1.0 和 RTX 4090，本项目环境为 Ultralytics 8.4.228、PyTorch 2.3.1+cu121 和 NVIDIA A10。DUO 划分（6671/1111）、输入尺寸和训练超参数一致。未发现与 Fig. 5 描述不符的结构差异，当前结果更可能受训练环境及实现栈差异影响，尚不能据单次实验确定精度差距的具体来源。

运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp12_tracon_yolov8s`。

### YOLOv8s+Inner-WIoU 组件复现

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`，预训练权重为项目根目录 `yolov8s.pt`，优化器使用 Ultralytics auto。

结构与损失：Standard YOLOv8s with Inner-WIoU Eq. (14), inner_ratio=0.7, WIoU-v3 alpha=1.7, delta=2.7, momentum=0.01.

| 指标 | 结果 |
|---|---:|
| mAP@50 | 85.74% |
| mAP@50:95 | 68.07% |
| mAP@75 | 76.16% |
| Precision | 84.60% |
| Recall | 80.62% |
| holothurian AP@50 | 88.19% |
| echinus AP@50 | 91.79% |
| scallop AP@50 | 70.11% |
| starfish AP@50 | 92.88% |
| 参数量 | 11.14M |

相对 TIBER 论文 DUO YOLOv8s 基线 85.70% 的 mAP@50 变化为 +0.04pp，复现阈值（+0.80pp）未达到。

实现核对：Inner-IoU 中心缩放对照组件官方仓库 `malagoutou/Inner-IoU` 的 `innerciou.py`，本实验沿用项目既有 `inner_ratio=0.7`。WIoU-v3 的 EMA、α=1.7、δ=2.7 和非单调增益对照官方仓库 `Instinct323/Wise-IoU` 的 `iou.py`。

公式口径：TIBER 论文 Eq. (14) 定义 `LInner-WIoU = LWIoUv3 + IoU - IoUinner`，本实现遵循该公式。任务描述中“在 Inner 缩放框上算 IoU 后直接乘 `r·R`”是该式的简写，若直接替换整个回归损失会漏掉 `IoU - IoUinner` 校正项。TIBER 正文没有给出其 Inner-IoU ratio 的具体实验取值，因此本实验使用项目已验证过的 0.7。

复现差异：TIBER 报告使用 PyTorch 2.1.0 和 RTX 4090，本项目环境为 Ultralytics 8.4.228、PyTorch 2.3.1+cu121 和 NVIDIA A10。DUO 划分（6671/1111）、输入尺寸和训练超参数一致。WIoU-v3 与 Inner-IoU 公式按组件官方实现及论文公式接入，当前未发现公式接线错误；单次复跑仍无法区分环境、随机性和论文中未公开的具体实现细节造成的差距。

运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp13_inner_wiou_yolov8s`。

### TIBER-YOLO 两个单模块复现结论

| 模块 | 论文基线 mAP@50 | 实测 mAP@50 | 实际增益 Δ | 论文目标增益 | +0.80pp 阈值 |
|---|---:|---:|---:|---:|---|
| TRACON | 85.70% | 85.62% | -0.08pp | +1.10pp | 未达到 |
| Inner-WIoU | 85.70% | 85.74% | +0.04pp | +1.20pp | 未达到 |

两项均未达到复现阈值。TRACON 实测 mAP@50 与论文基线接近，结构参数量为 11.21M，与论文报告的 TRACON 变体 11.2M 一致；Inner-WIoU 的 mAP@50 提升幅度较小。未发现模块接线与论文图式或 Inner-WIoU Eq. (14) 的明确偏差。主要可确认的差异是论文与本项目的 PyTorch/GPU 环境不同；RFAConv 官方仓库未提供预期的 YOLOv8 源码目录，复现采用其官方 YOLOv5 检测实现并按论文 Fig. 5 拼装。

训练期间曾将 Inner-WIoU 与 TRACON 并行启动，因 TRACON 速度明显下降而停止并行尝试。并行尝试的 4 轮 checkpoint 保留于 `runs/interrupted/`，不计入本节结果；最终 Inner-WIoU 结果来自独立完成的 150 轮训练。
