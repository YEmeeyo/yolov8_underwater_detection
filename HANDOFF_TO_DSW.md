# 项目交接任务书（给 DSW 上的 AI Agent）

> 你接手一个已在本地跑通的水下小目标检测项目。你没看过之前的任何对话，
> 请先完整读完本文件，再动手。所有关键约束都已写在这里，不要自作主张改动。

---

## 一、项目是什么

- 课题：**《面向水下场景的多尺度特征增强小目标检测方法研究》**（硕士毕业论文，目标 EI）
- 任务：基于 YOLOv8s 做模块化改造，提升水下小目标检测精度
- 数据集：**DUO**（水下目标检测，4 类：holothurian 海参 / echinus 海胆 / scallop 扇贝 / starfish 海星；train 6671 / test 1111，test 兼做验证与最终评估）
- 方法论：**三槽位模块化**——表征槽（主干下采样）→ 融合槽（neck 特征融合）→ 输出槽（检测头 + 回归损失）

## 二、当前进度（已完成的实验结果，best.pt 验证口径，imgsz=640）

| 实验 | mAP@50 | mAP@50:95 | mAP@75 | 结论 |
|---|---|---|---|---|
| YOLOv8s 基线 | 85.92% | 67.79% | 75.39% | 主基线 |
| +SPDConv（表征槽） | 85.53% | 67.68% | **75.69%**（P +1.61） | ✅ 已采用 |
| +RAB | 85.01% | 66.58% | 74.28% | ❌ 弃用 |
| +SPDConv+BiFPN（融合槽） | 85.02% | 66.86% | 74.78% | ❌ 弃用 |
| +SPDConv+CARAFE（融合槽） | — | — | — | ❌ 显存爆炸弃用 |

- 详细决策过程、失败根因分析、每类 AP 见 `results/experiment_log.md`（**务必先读这个文件**）。
- 核心认知：小目标的根因是"浅层高分辨率特征图上缺少检测分支"，
  只有对症成因的改造才有效（SPDConv 对症下采样丢细节→有效；注意力去噪、neck 融合→无效）。

## 三、你的任务（按顺序执行）

### 阶段 A：环境配置 + 验证（先做，别跳过）

1. 项目已从 GitHub 拉取到本地，`data/` 由用户另行上传（含 `data/DUO/images`、`data/DUO/labels`、`data/duo.yaml`）。
2. 在**项目根目录**执行：
   ```bash
   bash server/setup.sh
   ```
   它会自动：装 `ultralytics==8.4.228`（阿里云镜像）、把自定义模块补丁覆盖进 ultralytics 源码、把 `data/duo.yaml` 和 `src/tools/*.py` 里硬编码的 Windows 路径替换成当前 Linux 路径。
3. 跑冒烟测试：
   ```bash
   python server/smoke_test.py
   ```
   看到"冒烟测试全部通过"再继续。若 CUDA 不可用，检查 GPU 驱动/镜像。

### 阶段 B：开发输出槽（核心新工作）

在 **SPDConv 已采用的表征槽基础上**，实现输出槽两个模块，训练验证其级联收益。

**模块 1：P2 小目标检测头（160×160 检测分支）**

原理：YOLOv8s 的 Detect 默认只在 P3/P4/P5（80/40/20 分辨率）出框，DUO 的小目标
（扇贝等）在 80×80 的 P3 上仅占几像素、极易漏检。加一个 P2（160×160）分支，
让网络直接在高分辨率特征图上检测，是对症"小目标在深层消失"的正解。

改法：复制 `src/models/yolov8s-spd.yaml` 为 `src/models/yolov8s-spd-p2.yaml`，
head 在 P3（层15）之后继续上采样到 160×160，与主干层 2（160×160，128ch）concat
得到 P2，并把 PAN 下采样路径起点从 P3 改为 P2。完整内容如下（层号 = yaml 顺序，
注释标注了 concat 来源与通道数）：

```yaml
# YOLOv8s + SPDConv + P2 小目标检测头
nc: 4
scales:
  s: [0.33, 0.50, 1024]

backbone:
  - [-1, 1, SPDConv, [64, 1, 1]]   # 0-P1/2 (320)
  - [-1, 1, Conv, [128, 3, 2]]     # 1-P2/4 (160)
  - [-1, 3, C2f, [128, True]]      # 2  (160, 128ch) ← P2 特征
  - [-1, 1, Conv, [256, 3, 2]]     # 3-P3/8 (80)
  - [-1, 6, C2f, [256, True]]      # 4  (80, 256ch) ← P3 特征
  - [-1, 1, Conv, [512, 3, 2]]     # 5-P4/16 (40)
  - [-1, 6, C2f, [512, True]]      # 6  (40, 512ch) ← P4 特征
  - [-1, 1, Conv, [1024, 3, 2]]    # 7-P5/32 (20)
  - [-1, 3, C2f, [1024, True]]     # 8
  - [-1, 1, SPPF, [1024, 5]]       # 9  (20, 1024ch) ← P5 特征

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 10 (20→40)
  - [[-1, 6], 1, Concat, [1]]      # 11 cat 层6
  - [-1, 3, C2f, [512]]            # 12 (40)
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 13 (40→80)
  - [[-1, 4], 1, Concat, [1]]      # 14 cat 层4
  - [-1, 3, C2f, [256]]            # 15 (80, P3 输出)
  # ---- 新增 P2 上采样分支 ----
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 16 (80→160)
  - [[-1, 2], 1, Concat, [1]]      # 17 cat 层2 → 256+128=384
  - [-1, 3, C2f, [128]]            # 18 (160, P2 输出)
  # ---- PAN 下采样路径（起点改为 P2） ----
  - [-1, 1, Conv, [128, 3, 2]]     # 19 (160→80)
  - [[-1, 15], 1, Concat, [1]]     # 20 cat 层15 → 128+256=384
  - [-1, 3, C2f, [256]]            # 21 (80)
  - [-1, 1, Conv, [256, 3, 2]]     # 22 (80→40)
  - [[-1, 12], 1, Concat, [1]]     # 23 cat 层12 → 256+512=768
  - [-1, 3, C2f, [512]]            # 24 (40)
  - [-1, 1, Conv, [512, 3, 2]]     # 25 (40→20)
  - [[-1, 9], 1, Concat, [1]]      # 26 cat 层9 → 512+1024=1536
  - [-1, 3, C2f, [1024]]           # 27 (20)
  - [[18, 21, 24, 27], 1, Detect, [nc]]  # 28 Detect(P2,P3,P4,P5)
```

关键要点（务必核对）：
1. 主干层 2（C2f，128ch，160×160）就是现成的 P2 特征，直接 concat 复用，**主干零改动**。
2. Detect 的 from 从 `[15,18,21]` 改为 `[18,21,24,27]`（P2,P3,P4,P5），nc 仍 = 4 不变。
3. SPDConv / Concat 等自定义模块沿用 setup.sh 已注册的，**无需新增注册**。
4. 训练脚本仿照 `src/tools/train_spd_bifpn.py`：YAML 路径换成 p2 版、NAME 改 `exp5_spd_p2_yolov8s`、method 名改 `YOLOv8s+SPDConv+P2`。

**模块 2：Inner-CIoU 回归损失**

原理：Inner-IoU（arXiv:2311.02877）用"缩放辅助框"算 IoU——把 pred 与 GT 框按
中心不变、宽高×ratio 缩放，再在缩放框上算 CIoU。ratio<1 时聚焦框中心区域，
对小目标框（本身就小）的中心对齐更敏感，回归更稳。

接入点（`ultralytics/utils/loss.py`，行号已核实）：
- 第 142 行（`BboxLoss.forward` 内）：`iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)`，输入为 **xyxy 格式**（因 xywh=False）。
- 第 390 行（`v8DetectionLoss.__init__` 内）：`self.bbox_loss = BboxLoss(m.reg_max).to(device)`。

最小侵入改法（**不动 metrics.py 公共函数**，只在 loss.py 内改）：

```python
# ultralytics/utils/loss.py —— BboxLoss 改造
class BboxLoss(nn.Module):
    def __init__(self, reg_max: int = 16, inner_ratio: float | None = None):
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.inner_ratio = inner_ratio          # None=原 CIoU；<1=Inner-CIoU

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        fg_mask = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_mask].sum(-1, keepdim=True)
        pb, tb = pred_bboxes[fg_mask], target_bboxes[fg_mask]
        if self.inner_ratio is not None:        # 关键：inner 缩放
            pb, tb = self._inner_scale(pb), self._inner_scale(tb)
        iou = bbox_iou(pb, tb, xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        # ... 其余 DFL 部分保持原样不变

    def _inner_scale(self, boxes):
        """xyxy 框按 inner_ratio 中心缩放（中心不变，宽高×ratio）。"""
        x1, y1, x2, y2 = boxes.chunk(4, -1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w = (x2 - x1) * self.inner_ratio
        h = (y2 - y1) * self.inner_ratio
        return torch.cat([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

# v8DetectionLoss.__init__ 内（约第 390 行）实例化处同步改：
self.bbox_loss = BboxLoss(m.reg_max, inner_ratio=0.7).to(device)
```

超参消融建议：ratio 试 {0.5, 0.7, 0.9}，DUO 小目标场景通常 ratio<1 更优（从 0.7 起步）。
Inner-CIoU 可先单独训练（SPDConv+Inner-CIoU），再与 P2 头合并成完整输出槽
（SPDConv+P2+Inner-CIoU）做最终级联。每步都对照 SPDConv 单模块 85.53/67.68/75.69 验 +0.5pp。

**训练对比基准**：SPDConv 单模块 = 85.53% / 67.68% / 75.69%。
验收线：mAP@50:95 / mAP@75 / 扇贝 AP@50 任一项 **+0.5pp** 即判定输出槽成立。

### 阶段 C：训练、评估、记录

1. 训练脚本仿照 `src/tools/train_spd_bifpn.py` 写（它已有"训练 + best.pt 评估 + 写入 ablation.csv"的完整模板）。
2. 结果写入 `results/ablation.csv`，并把本次实验的决策/结果/原因分析追加进 `results/experiment_log.md`。

## 四、关键约束（务必遵守，违反会导致结果不可用）

1. **ultralytics 锁定 8.4.228**，不要升级。
2. **不要动 DSW 镜像自带的 torch**（应为 2.3.1+cu121）。装 ultralytics 时若 pip 想升级 torch，用 `--no-deps` 并手动补依赖，装完用 `python -c "import torch; print(torch.__version__)"` 确认仍是 2.3.1。
3. **自定义模块注册是硬前提**：SPDConv / BiFPN_Concat / RAB / CARAFE 是注册进 ultralytics 源码的（`server/patches/ultralytics/` 下有 6 个补丁文件，setup.sh 会自动覆盖）。**不要用纯 `pip install ultralytics` 的干净包直接加载 `yolov8s-spd*.yaml`**，会报 Unknown module。
4. **batch 必须保持 16**：基线、SPDConv 都是 batch=16 口径，改成 32 会破坏消融可比性，级联收益说不清。
5. **数据只认 `data/DUO/images` + `data/DUO/labels` + `data/duo.yaml`**；`data/DUO_modelscope`（8.5G）是无关的原始格式，忽略即可。
6. 训练配置全程统一：imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4（Linux 下可提 8）。

## 五、汇报要求

每完成一个阶段，简要汇报：做了什么、关键结果数字、是否达标、遇到的问题。结果同时落盘到 `results/` 下的对应文件，保证和本地记录格式一致。
