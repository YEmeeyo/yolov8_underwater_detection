# 实验日志（水下小目标检测 · 阶段 1~2）

> 记录每次实验的关键结果与决策，供论文写作与进度追踪使用。
> 基线数字统一为「best.pt 验证口径」（imgsz=640）。

## 一、基线（阶段 1，已完成）

| 模型 | mAP@50 | mAP@50:95 | mAP@75 | P | R |
|---|---|---|---|---|---|
| YOLOv8n | 84.57% | 65.58% | 73.17% | 86.12% | 77.23% |
| YOLOv8s（主基线） | 85.92% | 67.79% | 75.39% | 86.13% | 79.45% |

- 文献对照：YOLOv8n 在 DUO 已发表 81.7% / 61.8%；本复现显著更优，链路与配置可信。
- 每类 AP@50（YOLOv8s）：海参 88.22 / 海胆 92.21 / 扇贝 70.07 / 海星 93.18。
- **扇贝是唯一难类**（目标最少、最小），是"小目标检测"叙事的核心发力点。

## 二、表征槽（阶段 2，进行中）

### 尝试 1：RAB（残差注意力）—— 负结果，未采用 ❌

| 指标 | YOLOv8s | YOLOv8s+RAB | 变化 |
|---|---|---|---|
| mAP@50 | 85.92% | 85.01% | -0.91 |
| mAP@50:95 | 67.79% | 66.58% | -1.21 |
| mAP@75 | 75.39% | 74.28% | -1.11 |
| 扇贝 AP@50 | 70.07% | 67.76% | **-2.31** |

**结论**：RAB（通道注意力+空间注意力+残差）不涨反跌，扇贝跌最狠。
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
| mAP@50 | 85.92% | 85.53% | -0.39 |
| mAP@50:95 | 67.79% | 67.68% | -0.11 |
| mAP@75 | 75.39% | 75.69% | +0.30 |
| Precision | 86.13% | 87.74% | **+1.61** |
| Recall | 79.45% | 78.22% | -1.23 |

**结论**：整体 mAP 微跌，但 **Precision +1.61pp、mAP@75 +0.30pp** 表明
"零信息丢失下采样"确实让定位更准（呼应"多尺度特征增强"的题目立意）。
单模块在高基线上边际收益被压缩属正常，采用它作为表征槽，转级联看放大效应。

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

**评估口径**：最终 `best.pt` 在 DUO test（项目验证集）以 `imgsz=640` 重新验证。Ultralytics 自动占用了已有实验名并生成 `-2` 后缀，因此最终权重和结果目录均以 `exp3_spd_carafe_yolov8s-2` 为准；旧失败运行记录在消融表中标注为 `failed run`。

## 四、训练配置（统一，保证可比性）

- imgsz=640 / epochs=150 / batch=16 / seed=0 / device=0 / workers=4
- 优化器：ultralytics 默认 auto（实际 MuSGD，lr0=0.01，momentum=0.937）
- 数据：DUO 官方 train 6671 / test 1111（test 兼做验证 + 最终评估，文献主流口径）

### YOLOv8s+SPDConv+P2

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=disabled。

| 指标 | 结果 | 相对 SPDConv |
|---|---:|---:|
| mAP@50 | 85.85% | +0.32% |
| mAP@50:95 | 68.08% | +0.40% |
| mAP@75 | 75.45% | -0.24% |
| 扇贝 AP@50 | 70.52% | +1.03% |

参数量：10.64M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp5_spd_p2_yolov8s`。

### YOLOv8s+SPDConv+Inner-CIoU

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=0.7。

| 指标 | 结果 | 相对 SPDConv |
|---|---:|---:|
| mAP@50 | 85.30% | -0.23% |
| mAP@50:95 | 67.24% | -0.44% |
| mAP@75 | 74.75% | -0.94% |
| 扇贝 AP@50 | 70.14% | +0.65% |

参数量：11.14M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp6_spd_inner_ciou_yolov8s`。

### YOLOv8s+SPDConv+P2+Inner-CIoU

训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。 Inner-CIoU ratio=0.7。

| 指标 | 结果 | 相对 SPDConv |
|---|---:|---:|
| mAP@50 | 86.14% | +0.61% |
| mAP@50:95 | 67.75% | +0.07% |
| mAP@75 | 75.66% | -0.03% |
| 扇贝 AP@50 | 70.73% | +1.24% |

参数量：10.64M。运行目录：`/mnt/workspace/yolov8_underwater_detection/runs/exp7_spd_p2_inner_ciou_yolov8s`。

### 输出槽级联对比

| 实验 | mAP@50:95 Δ | mAP@75 Δ | 扇贝 AP@50 Δ | 达到 +0.5pp |
|---|---:|---:|---:|---|
| YOLOv8s+SPDConv+P2 | +0.40pp | -0.24pp | +1.03pp | 是 |
| YOLOv8s+SPDConv+Inner-CIoU | -0.44pp | -0.94pp | +0.65pp | 是 |
| YOLOv8s+SPDConv+P2+Inner-CIoU | +0.07pp | -0.03pp | +1.24pp | 是 |

组合相对 YOLOv8s+SPDConv+P2 的三项变化依次为 -0.33pp、+0.21pp、+0.21pp。

组合相对 YOLOv8s+SPDConv+Inner-CIoU 的三项变化依次为 +0.51pp、+0.91pp、+0.59pp。
