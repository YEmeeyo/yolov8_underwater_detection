# 项目文献清单（papers）

> 本项目（面向水下场景的多尺度特征增强小目标检测）相关论文的下载与追踪清单。
> 更新日期：2026-12-09

## 一、已下载（8 篇，均可直接打开阅读）

### A. 方法论模块原论文（papers/method/）—— 写论文"方法"章节必引

| 文件 | 论文 | 对应槽位/作用 |
|---|---|---|
| SPDConv_2208.03641.pdf | SPD-Conv: No More Strided Convolutions or Pooling | **表征槽**（当前采用，替换 stride 下采样） |
| CARAFE_1905.02188.pdf | CARAFE: Content-Aware ReAssembly of FEatures | **融合槽**（当前采用，内容感知上采样） |
| EfficientDet_BiFPN_1911.09070.pdf | EfficientDet（BiFPN 加权双向特征金字塔） | **融合槽**（候选模块） |
| InnerIoU_2311.02877.pdf | Inner-IoU: More Effective Intersection over Union Loss | **输出槽**（候选损失函数） |
| WiseIoU_2301.10051.pdf | Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing | **输出槽**（候选损失函数） |
| SIoU_2205.12740.pdf | SIoU: More Powerful Learning for Bounding Box Regression | **输出槽**（候选损失函数） |

### B. 水下检测种子文献（papers/underwater/）

| 文件 | 论文 | 作用 |
|---|---|---|
| DUO_dataset_2106.05681.pdf | A Dataset and Benchmark of Underwater Object Detection for Robot Picking（Liu et al., ICMEW 2021） | **数据集原论文**，写数据章节必引 |
| BSE-YOLO_Sensors2025.pdf | BSE-YOLO: An Enhanced Lightweight Multi-Scale Underwater Object Detection Model（Sensors 2025, 开放获取） | 种子文献，含 DUO 基线数字 |

## 二、待下载（无法自动获取，需你在知网/学校图书馆下）

### C. 中文期刊论文（知网 CNKI / 万方 检索，都是种子文献）

| # | 论文 | 期刊 | 与你项目的关联 |
|---|---|---|---|
| 1 | ESA-YOLOv8 | 电子测量与仪器学报 | 含 DUO 基线表，mAP 对照 |
| 2 | SF-Bi-YOLOv8 | 应用光学 | 自注意力 + 改进金字塔，融合槽参考 |
| 3 | 面向水下复杂环境的 RT-DETR 优化 | 浙江大学学报（工学版） | 含 DUO 基线表（YOLOv8-M 85.6%/65.4%） |
| 4 | RSD-YOLO | 电光与控制 | R-C2f + FPN-SL + Inner-CIoU，三槽位全改参考 |
| 5 | ERMS-YOLOv8 | 重庆邮电大学学报 | EfficientViT + RepGFPN + MLCA + SIoU |
| 6 | YOLO-sea | 计算机工程与应用 | **SPDConv + PSCEA + DSCELAN，与你的 SPDConv 路线直接相关** |

### D. 付费英文论文（需机构订阅 / 学校图书馆数据库）

| # | 论文 | 来源 | 与你项目的关联 |
|---|---|---|---|
| 7 | RGM-YOLO: Enhanced underwater object detection via attention mechanism and dilated large-kernel networks | Springer *The Visual Computer*, DOI: 10.1007/s00371-025-03870-4 | **RAB 模块的来源**（你表征槽尝试 1 用的就是它的 RAB）；有开源代码 github.com/down-with-me/RGM-YOLO |
| 8 | A systematic review and analysis of deep learning-based underwater object detection（Xu et al.） | *Neurocomputing* 527:204-232, DOI: 10.1016/j.neucom.2023.01.056 | 水下检测综述，写"相关工作"章节的权威引用 |

## 三、补充说明

- **RGM-YOLO 为什么要读**：你表征槽第一次尝试的 RAB（残差注意力）正是出自这篇。它证明了"注意力去噪"在 DUO 上能涨点（该文报 89.7% mAP@50），但我们复现时单模块不涨——这正是你论文里可以讨论的"模块单独 vs 级联"差异点。PDF 虽付费，但 GitHub 有完整代码可参考其 RAB 实现。
- **YOLO-sea 为什么要读**：它用的 SPDConv 跟你现在表征槽的方案同源，读完能帮你确认"SPDConv 到底该怎么注入、涨多少"的预期，是最近的直接对标。
- **知网下载建议**：中文期刊论文用学校图书馆的知网（CNKI）账号免费下载；英文付费论文用学校图书馆的 Web of Science / 出版社数据库（Springer、Elsevier）下载。

## 四、下载脚本

- `src/tools/download_papers.sh`：批量下载脚本（已用完，保留备用，可自行追加新论文 URL）。
