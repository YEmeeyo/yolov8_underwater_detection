# HANDOFF — 水下小目标检测项目交接书

> 你接手的是一个**已经跑通、已有 11 行完整消融表、只剩最后一块拼图没做**的硕士论文项目。
> 你没看过任何对话历史。本文件自包含：读完你就知道项目到哪一步、下一步唯一要做的事、
> 以及换机器时怎么在两小时内把环境重建起来。
>
> 本文件替代旧版 `HANDOFF_TO_DSW.md`（已删除）。内容**与具体服务器无关**，
> DSW / 阿里云 / AutoDL / 任何一台 A10·4090·L4 机器通用。

---

## 0. 一页纸速览

| 项 | 内容 |
|---|---|
| 课题 | 《面向水下场景的多尺度特征增强小目标检测方法研究》（硕士毕业论文，目标 EI） |
| 数据集 | DUO，4 类（holothurian 海参 / echinus 海胆 / scallop 扇贝 / starfish 海星），train 6671 / test 1111 |
| 网络 | YOLOv8s + 三槽位模块化改造（表征槽 → 融合槽 → 输出槽） |
| 已定稿方案 | **YOLOv8s + SPDConv + P2 头**（85.85 / **68.08** / 75.45 / 扇贝 70.52，参数 10.64M） |
| 已有数据 | 11 行完整消融表（含每类 AP）：`results/ablation_unified.csv` |
| **你唯一要做的实验** | **SPDConv + P2 + Inner-WIoU**（三槽位级联的最后一块拼图），单次约 2.5~3 小时。**代码已全部就绪，一条命令即可开跑**（见 §3.4） |
| 验收线 | 相对 SPDConv+P2 基准，mAP@50:95 或 mAP@75 或 扇贝 AP **+0.5pp** 才算成立 |
| 交付物 | 1 个新 CSV 行 + 1 段实验日志 + 1 个明确判定（采纳 / 中性 / 负结果） |

**三句话交代现状**：
1. 表征槽（SPDConv）已定稿，融合槽两个候选（BiFPN / CARAFE）全负、该槽位已放弃；输出槽 P2 头是主力增益来源，已定稿为最终方案。
2. 唯一没测过的组合就是"P2 头 + TIBER 的 Inner-WIoU 损失"，缺它则论文的三槽位级联故事在输出槽内部是断的。
3. 主表数字全部统一到"YOLOv8s 基线 seed1-3 均值（85.25 / 67.74 / 75.26 / 扇贝 67.77）"这一个基准上，**任何新实验的 Δ 都必须相对这个基准算**，不许再换基准。

---

## 1. 固定事实（不要改）

- **统一超参口径**：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`，`optimizer=auto`
  （8.4.228 下实际落到 MuSGD）、lr0=0.01 / momentum=0.937 / weight_decay=0.0005、
  patience=100 / close_mosaic=10 / cache=false、AMP 开启（ultralytics 默认）。全部取自 `runs/exp5_spd_p2_yolov8s/args.yaml`，照抄即可。
- **评估口径**：训练结束后用 `best.pt` 在 DUO test（1111 张，兼做 val 与最终评估，文献主流口径）以 `imgsz=640` 重新 val 一次，取这次的数字，**不是** `results.csv` 最后一行的数字。
- **数据路径**：只认 `data/DUO/images` + `data/DUO/labels` + `data/duo.yaml`。`data/DUO_modelscope`（8.5G）是无关的原始格式，忽略、不要传、不要动。
- **目录约定**：`runs/<name>/` 存训练产物；`results/` 存账本；`src/models/*.yaml` 存网络结构；`server/patches/` 存 ultralytics 源码补丁。

## 2. 进度全景

### 2.1 三个槽位的定稿状态

| 槽位 | 候选 | 结论 |
|---|---|---|
| 表征槽（主干 stem） | **SPDConv** | ✅ 定稿。mAP@75 +0.43、P +0.78、扇贝 +1.72，mAP@50:95 持平 |
| 表征槽 | RAB 残差注意力 | ❌ 负（mAP@50:95 -1.16） |
| 融合槽（neck） | BiFPN / CARAFE | ❌ 全负（-0.88 / -0.40），**已放弃该槽位，不要重跑** |
| 输出槽（检测头） | **P2 小目标检测头** | ✅ 定稿，主力增益（mAP@50:95 +0.34、扇贝 +2.75、参数还降 0.5M） |
| 输出槽（回归损失） | Inner-CIoU | ❌ 负（-0.50）；叠在 P2 上也无增益（+0.01） |
| 输出槽（回归损失） | Inner-WIoU（TIBER） | ⚠️ 单模块 +0.33（mAP@75 +0.90），**但从未与 P2 组合过 → 这就是你接下来的实验** |

### 2.2 已有主表（11 行，全部有每类 AP）

唯一论文引用表：`results/ablation_unified.csv`。摘录关键行（Δ 相对 seed1-3 均值基线）：

| 方案 | mAP@50 | Δ | mAP@50:95 | Δ | mAP@75 | Δ | 扇贝 | Δ | 参数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s 基线（seed1-3 均值） | 85.25 | — | 67.74 | — | 75.26 | — | 67.77 | — | 11.14M |
| +RAB | 85.01 | -0.24 | 66.58 | -1.16 | 74.28 | -0.98 | 67.76 | -0.01 | 11.14M |
| +SPDConv（表征槽） | 85.53 | +0.28 | 67.68 | -0.06 | 75.69 | +0.43 | 69.49 | +1.72 | 11.14M |
| +SPDConv+BiFPN | 85.02 | -0.23 | 66.86 | -0.88 | 74.78 | -0.48 | 69.18 | +1.41 | 11.14M |
| +SPDConv+CARAFE | 85.16 | -0.09 | 67.34 | -0.40 | 74.94 | -0.32 | 67.84 | +0.07 | 11.30M |
| **+SPDConv+P2（定稿方案）** | 85.85 | +0.60 | **68.08** | **+0.34** | 75.45 | +0.19 | **70.52** | **+2.75** | **10.64M** |
| +SPDConv+Inner-CIoU | 85.30 | +0.05 | 67.24 | -0.50 | 74.75 | -0.51 | 70.14 | +2.37 | 11.14M |
| +SPDConv+P2+Inner-CIoU | 86.14 | +0.89 | 67.75 | +0.01 | 75.66 | +0.40 | 70.73 | +2.96 | 10.64M |
| +YOLOv8s+P2（去 SPDConv 对照） | 86.06 | +0.81 | 67.98 | +0.24 | 76.00 | +0.74 | 69.60 | +1.83 | 10.64M |
| +TRACON（文献复现） | 85.62 | +0.37 | 67.88 | +0.14 | 75.49 | +0.23 | 69.26 | +1.49 | 11.21M |
| +Inner-WIoU（文献复现） | 85.74 | +0.49 | 68.07 | +0.33 | **76.16** | **+0.90** | 70.11 | +2.34 | 11.14M |

**判定规则（全表统一）**：以 mAP@50:95 与 mAP@75 为准。**不要用扇贝单列判负**——扇贝基线 std 达 0.74pp，
单类波动大，曾因此误判。详细决策过程、每个负结果的根因分析见 `results/experiment_log.md`（**必读**）。

### 2.3 两个尚未闭环的小尾巴（知道就行，不急）

1. `+SPDConv` 一行是主表里唯一的**本地单次运行**（其余为 DSW 上的 A10 结果）。补跑一次即可彻底统一环境口径（约 1 小时）。
2. `+SPDConv+P2` 只有单次运行，没做 seed 1/2/3 重复。现有论文里那句"t=5.66 (p<0.05)"是用 DSW 基线 std 做的**单样本**检验；若审稿要求，需补 3 次重复再做等方差检验（约 9 小时）。
   **这两项都不阻塞下面第 3 节的实验**，先做新实验。

### 2.4 文献复现结论（已写进论文，不要重复做）

TIBER-YOLO（IMTAS 2026, DOI 10.1007/s44295-026-00111-9）的两个单模块已在同一 DUO 口径下复现：
TRACON 85.62%（论文基线 85.70%，-0.08）、Inner-WIoU 85.74%（+0.04），**均未达 +0.80pp 复现阈值**。
细节见 `results/experiment_log.md` 末两节。原始论文 PDF：`papers/underwater/TIBER-YOLO_Springer2026.pdf`。

### 2.5 写作进度

**正文尚未开始**：`paper/` 与 `figures/` 目录都是空的，目前只有实验侧资产（11 行消融表 + 4 次基线 + 2 个文献复现 + 1 篇实验日志）。
文献库已就位：`papers/underwater/` 下 4 篇（TIBER-YOLO、BSE-YOLO、TIDE-YOLO、DUO 数据集原文）。
所以这个实验做完 = **实验部分收口**，之后才是画图（PR 曲线 / 消融柱状图 / 检测可视化）与写作。别在实验没闭环时提前开写。

---

## 3. 你要做的实验：SPDConv + P2 + Inner-WIoU

### 3.1 目的与先验（先看清风险，别抱太大期望）

- **为什么要做**：三槽位级联故事里，输出槽只测了"P2 头"和"P2 头 + Inner-CIoU"，没测"P2 头 + Inner-WIoU"。
  这是审稿人最容易问的一句："TIBER 的 Inner-WIoU 在你最优的 P2 结构上表现如何？"——必须有数字。
- **诚实的先验**：偏弱。同类实验 `+SPDConv+P2+Inner-CIoU` 已经显示 67.75（比 P2 单独 68.08 还低 0.33），
  说明**P2 头把定位瓶颈吃掉之后，Inner 系损失的边际收益接近零**。Inner-WIoU 的机制（WIoU-v3 动态聚焦 +
  Inner-IoU 中心敏感）同样主要作用于框回归，很可能重复这个模式。
- **所以本实验的价值不在"涨点"，而在"闭环"**：涨了就是最终方案升级，不涨就是一个有价值的负结果
  （证明"损失函数改造在定位瓶颈已解决后无效"，与 exp7 互为佐证，正好支撑"干预必须对症成因"这条主线）。

### 3.2 代码已就位（**不需要改任何文件**）

实验所需的两个改动**已经在仓库里提交好了**，你只需要跑命令：

| 文件 | 状态 | 内容 |
|---|---|---|
| `src/models/yolov8s-spd-p2-wiou.yaml` | ✅ 已建 | 与 `yolov8s-spd-p2.yaml` 结构逐行一致（已逐行比对：34 行结构行全部保留，仅多 2 个键） |
| `src/tools/train_output_slot.py` | ✅ 已加 | `EXPERIMENTS["p2_wiou"]` → `exp14_spd_p2_inner_wiou_yolov8s`，`P2_WIOU_YAML` 常量已声明 |
| `server/patches/ultralytics/utils/loss.py` | ✅ 无需改 | Inner-WIoU 早就实现了（exp13 用的就是它），本次只是把它和 P2 结构第一次拼在一起 |

新 yaml 的关键 6 行（`backbone` / `head` 与 p2 版完全一致，此处省略）：

```yaml
nc: 4
scales:
  s: [0.33, 0.50, 1024]
inner_iou_ratio: 0.7     # ← 相对 p2 版新增
inner_wiou: true         # ← 相对 p2 版新增
```

**为什么是两个键**：`loss.py` 的 `v8DetectionLoss.__init__` 会读
`model.yaml["inner_iou_ratio"]` 与 `model.yaml["inner_wiou"]`，据此实例化 `BboxLoss(inner_wiou=True)`，
走 TIBER Eq.(14) 的 `L = L_WIoUv3 + IoU - IoU_inner`。**两个键必须同时存在**——只写 `inner_wiou: true`
会在 `BboxLoss.__init__` 里直接抛 `ValueError: Inner-WIoU requires inner_ratio`。
所以如果你想照着自己再建一个变体（比如 ratio=0.5 或 0.9），照抄这两行、改数字即可，别只写一个键。

> 别把 `inner_iou_ratio` 写进 `EXPERIMENTS` 条目的 `inner_ratio` 字段：脚本会据此另存一份
> `runs/model_configs/p2_wiou.yaml` 并训练它。本次特意置 `None`，直接用 yaml 原文件，少一层间接。

### 3.3 训练前自检（务必跑，30 秒，能挡住 90% 的配置失效）

```bash
python - <<'PY'
import torch
from ultralytics import YOLO
m = YOLO("src/models/yolov8s-spd-p2-wiou.yaml")
det = m.model.model[-1]
m.model.eval()
m.model(torch.zeros(1, 3, 640, 640))          # 触发 stride 初始化
print("loss 开关:", m.model.yaml.get("inner_iou_ratio"), m.model.yaml.get("inner_wiou"))
print("Detect 层数 nl =", det.nl, "| stride =", det.stride.tolist())
print("参数量 =", round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2), "M")
PY
```

**期望输出**：`loss 开关: 0.7 True`、`nl = 4`、`stride = [4, 8, 16, 32]`、`参数量 = 10.64 M`。
任何一项不符（nl=3、inner_wiou=None、参数量 11.14M）立刻停下排查，**不要带着错误配置烧两小时卡时**。

顺手确认补丁在位：
```bash
python -c "import ultralytics,os;print(os.path.dirname(ultralytics.__file__))" | \
  xargs -I{} grep -c inner_wiou {}/utils/loss.py     # 应 ≥ 5
```

### 3.4 运行（一条命令）

```bash
cd <项目根目录>
python src/tools/train_output_slot.py --experiment p2_wiou
```

要挂后台跑（推荐，退出 SSH 不中断、日志可回看）：

```bash
cd <项目根目录>
nohup python -u src/tools/train_output_slot.py --experiment p2_wiou \
  > runs/train_p2_wiou.log 2>&1 &
tail -f runs/train_p2_wiou.log     # 看进度；Ctrl+C 只退出 tail，不影响训练
```

脚本会：`YOLO(yaml).load(yolov8s.pt)` → 训练 150 轮到 `runs/exp14_spd_p2_inner_wiou_yolov8s/` →
用 `best.pt` 在 test 上重新 val → 自动写入 `results/ablation.csv` 与 `results/experiment_log.md` →
末尾打印一行 `YOLOv8s+SPDConv+P2+Inner-WIoU: mAP50=..., mAP50-95=..., mAP75=...`。

**中途要停**：`ps aux | grep train_output_slot` 找到 PID 后 `kill <PID>`。已训完的 epoch 会留在
`runs/exp14*/weights/last.pt`，可用 `resume` 续训；但**正式结果请一次跑完**，续训的 lr schedule 与一次性训练不完全等价。

**预期耗时**：A10 上 exp5（P2）用了 8744s≈2.4h，exp13（Inner-WIoU）6425s≈1.8h，本实验约 **2.5~3.2 小时**。
**显存**：P2 分支多一个 160×160 检测头，A10 24GB 上 batch=16 正常（exp5 已验证）。若新机器 ≤12GB 显存，
先试一次看是否 OOM；**不要擅自把 batch 改成 8**（会破坏与全部已有结果的 batch=16 口径），OOM 就停下来报告。

### 3.5 结果判读规则（直接照这个判定，别自由发挥）

基准 = `+SPDConv+P2`：**85.85 / 68.08 / 75.45 / 扇贝 70.52**。

| 档 | 条件（相对 SPDConv+P2） | 处置 |
|---|---|---|
| **A 采纳** | mAP@50:95 ≥ 68.58（+0.50）**且** 扇贝 AP ≥ 70.52 **且** mAP@75 ≥ 75.45 | 升级为最终方案。需补 seed 1/2/3 重复（约 9 小时）再进主表；论文主表与摘要改数字 |
| **B 中性** | 落在 68.08~68.58，或三项互有输赢但都没到 +0.5 | **最终方案保持 SPDConv+P2 不变**。新实验作为"并列可选方案"入消融表，正文一句话交代"损失函数替换未带来额外收益，但参数量与速度不受影响" |
| **C 负结果** | mAP@50:95 < 68.08 | 记为负结果入库。与 exp7（P2+Inner-CIoU，-0.33）并列，写成"P2 头解决定位瓶颈后，Inner 系回归损失无额外收益"，直接强化"干预必须对症成因"的主线 |
| **D 边界** | 与 68.08 差距在 ±0.20 以内 | **不许下结论**。单次运行观测波动可达 0.2~0.5pp（基线 3 次观测范围就横跨 0.84pp），先补至少 3 次重复再判 |

**特别提醒**：如果只涨在 mAP@50（这个指标已经 85+ 快饱和）而 mAP@50:95 不涨，按 B 档处理——
本项目从早期就把判定改成看 mAP@50:95 / mAP@75，理由是不再让接近饱和的 mAP@50 掩盖真实差异。

### 3.6 结果落盘（三处都要写，脚本只帮你写前两处）

1. `results/ablation.csv` —— 脚本自动 append（原始账本，含每类 AP）。**检查一眼**：方法名、run_dir、参数是否正确。
2. `results/experiment_log.md` —— 脚本自动 append 一段，Δ 已按统一基准（85.25 / 67.74 / 75.26 / 67.77）计算（2026-12-12 已修正，见第 6 节坑 1），核对一眼数字即可。**但要手工补上"结论 / 原因分析 / 是否采纳"三句**——脚本只会写指标表。
3. `results/ablation_unified.csv` —— **脚本不会写这张表，必须手工加一行**。列顺序：

   `method, mAP50, d50, mAP50_95, d5095, mAP75, d75, d_verdict, precision, recall, holothurian_AP50, echinus_AP50, scallop_AP50, d_scallop, starfish_AP50, params_M, run_dir, env_tag`

   格式照抄 `YOLOv8s+SPDConv+P2` 那一行：百分比两位小数、Δ 带符号两位小数、`d_verdict` ∈ {positive, neutral, negative}、
   `env_tag` = `DSW-run` 或 `local-run`（跑在新机器上就写新机器的 tag，如 `autodl-run`，**环境要如实记录**）。
   加完用下面这段校验，四类 AP 均值必须等于 mAP50（差 ≤0.01），不通过说明你填错了列：

   ```bash
   python - <<'PY'
   import csv
   rows = list(csv.DictReader(open("results/ablation_unified.csv", encoding="utf-8")))
   for r in rows:
       v = [r["holothurian_AP50"], r["echinus_AP50"], r["scallop_AP50"], r["starfish_AP50"]]
       if any(x.strip() == "" for x in v):
           print("空白:", r["method"]); continue
       m = sum(float(x) for x in v) / 4
       if abs(m - float(r["mAP50"])) > 0.01:
           print("不一致:", r["method"], m, r["mAP50"])
   print("校验完成")
   PY
   ```

---

## 4. 换服务器：环境重建（2 小时内可完成）

> **顺序建议**：如果旧机器（DSW 余额）随时会停，**先把第 3 节这个实验跑完（约 3 小时）再迁移**，
> 不要先迁再跑——迁移后光重建环境 + 验证就要 2 小时，而且会引入新的环境变量（新 GPU/驱动），
> 让这次实验的结果挂上一个陌生 `env_tag`，与其他 11 行不可直接比。旧机器只要能撑 3 小时就先榨干它。

### 4.1 需要什么

- **GPU**：≥16GB 显存（A10 24G / 4090 24G / L4 24G 均可，A10 是历史结果所用卡）。要跑 P2 变体就别用 ≤12GB 的卡。
- **镜像**：Python 3.10+、CUDA 12.x、**PyTorch 2.3.1+cu121**（历史结果的环境）。其它 2.x 版本也能跑，但**必须在交接记录里注明换了环境**，因为精度会有 ±0.2pp 级差异。
- **磁盘**：数据 3.0G + 每个实验目录约 47M（`best.pt`/`last.pt` 各 22M + 曲线图） + 预训练权重，留 30G 以上比较稳。

### 4.2 上传清单

| 必传 | 内容 |
|---|---|
| ✅ | 整个仓库（`git clone` 或打包 `scp`）。GitHub 私有库 `git@github.com:YEmeeyo/yolov8_underwater_detection.git`，需要 SSH key |
| ✅ | `data/DUO/`（3.0G：images + labels + annotations）、`data/duo.yaml` |
| ✅ | `yolov8s.pt`（预训练权重，项目根目录） |
| ✅ | `results/`（账本，**新实验要往里 append，不传会断账**） |
| 可选 | `runs/`（实测 941M，13 个实验目录。只在"想不重新训练、直接复评已有权重"时才需要） |
| ❌ 不要传 | `data/DUO_modelscope/`（8.5G 无关原始格式）、`data/__MACOSX`、`runs/smoke_*` 与 `runs/interrupted/` |

### 4.3 一键配置 + 手工兜底

```bash
cd <项目根目录>
bash server/setup.sh          # 装 ultralytics 8.4.228 + 覆盖 8 个补丁 + 替换 Windows 路径
python server/smoke_test.py   # 必须看到"冒烟测试全部通过"
```

`setup.sh` 干了 5 件事：① `pip install ultralytics==8.4.228`（默认走阿里云镜像，**境外机器把 `-i https://mirrors.aliyun.com/pypi/simple/` 删掉**）；
② 定位 site-packages；③ 覆盖 `nn/modules/{spd,tracon,bifpn,rab,carafe,__init__}.py`、`nn/tasks.py`、`utils/loss.py`；
④ 把 `data/duo.yaml` 与 `src/tools/*.py` 里的 Windows 硬编码路径 sed 成当前绝对路径；⑤ 打印 torch/CUDA/GPU 与模块导入结果。

若 `setup.sh` 跑不通（换镜像、无 sudo、路径含特殊字符等），手工等价步骤：

```bash
pip install "ultralytics==8.4.228"
SITE=$(python -c "import ultralytics,os;print(os.path.dirname(ultralytics.__file__))")
cp server/patches/ultralytics/nn/modules/*.py "$SITE/nn/modules/"
cp server/patches/ultralytics/nn/tasks.py    "$SITE/nn/"
cp server/patches/ultralytics/utils/loss.py  "$SITE/utils/"
# 路径替换（注意 base 里不能有 # 符号，sed 用 # 作分隔符）
BASE=$PWD
sed -i "s#D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection#$BASE#g" data/duo.yaml src/tools/*.py
grep -n "^path:" data/duo.yaml    # 必须指向 $BASE/data/DUO，否则训练会报数据集找不到
grep -rn "D:/CodeProjects" src/ data/ | head   # 应为空
```

### 4.4 四种常见故障

| 现象 | 原因 | 处置 |
|---|---|---|
| `Unknown module 'SPDConv'` / `KeyError: 'SPDConv'` | 补丁没覆盖（用了干净 pip 包） | 重跑 `setup.sh` 第 3 步；确认 `nn/tasks.py` 里能 grep 到 `SPDConv` |
| `ValueError: Inner-WIoU requires inner_ratio` | yaml 只写了 `inner_wiou: true` 漏了 ratio | 按 3.2 ① 补齐两个键 |
| `AssertionError: Dataset ... not found` / 路径还是 `D:/...` | sed 没命中（`.py` 里路径写法不同或已改过一遍） | `grep -rn "D:/CodeProjects" src/ data/` 手工替换；新机器上路径只该出现一次替换 |
| `torch.cuda.OutOfMemoryError` | 显存不足（尤其 P2 变体 + 小卡） | 先 `nvidia-smi` 确认没被别的进程占着；仍 OOM 就**停下报告**，不要私自改 batch |

---

## 5. 硬约束（违反会导致结果不可用）

1. **ultralytics 锁 8.4.228**。不要升级、不要 `pip install -U`。所有历史数字都出自这个版本 + 上述 8 个补丁。
2. **不要动镜像自带 torch**（历史环境 2.3.1+cu121）。装 ultralytics 时若 pip 想重装 torch，用 `--no-deps` 手动补依赖，装完 `python -c "import torch;print(torch.__version__)"` 复核。
3. **自定义模块靠源码补丁注册**，不是 pip 包自带。`server/patches/ultralytics/` 下 8 个文件是硬前提，别删、别只 cp 一半。
4. **batch 必须 16**。基线、SPDConv、P2、所有文献复现全是 16，改 32 或 8 会让整张消融表失去可比性。
5. **训练超参五件套不许改**：imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4。`workers` 只影响速度不影响结果，但也保持 4。
6. **Δ 基准只有一个**：YOLOv8s seed1-3 均值 85.25 / 67.74 / 75.26 / 扇贝 67.77。不许换成单次基线、不许换成"最好的那一次"、不许删掉跑得差的记录——历史上有过这类提议，被明确否决，因为那是 cherry-picking，且会让结论反转。
7. **判定看 mAP@50:95 / mAP@75，不看扇贝单列**。扇贝 std 0.74pp，是最容易误判的一列。
8. **新实验必须写 `env_tag`**。不同显卡/驱动/框架版本之间有 ±0.2pp 级差异，混在一起会说不清。

---

## 6. 已知坑（都是踩过的，务必看）

1. ~~`train_output_slot.py` 的 `append_log()` 里基线是过期的~~ —— **已修（2026-12-12）**。
   原来硬编码 `{mAP50: 0.8592, mAP50_95: 0.6779, mAP75: 0.7539, scallop: 0.7007}`（已归档的本地 seed0 旧基线），
   现已改为统一基准 `0.8525 / 0.6774 / 0.7526 / 0.6777`，日志小标题也改成"Δ 相对 YOLOv8s 基线（seed1-3 均值）"。
   **若你后来又改了基准，记得同步这一个函数**——它和 `ablation_unified.csv` 是两处独立的硬编码，容易再次脱钩。
2. **脚本只写 `results/ablation.csv`（原始账本），从不写 `results/ablation_unified.csv`（论文引用表）**。
   后者要手工加行，见 3.6。
3. **`ablation.csv` 是纯 append 账本**，6 个训练脚本都会往里追加，重复跑会追加重复行。**不要用脚本整理的思路重写这个文件**；清理脏行只能手工删单行（历史上有过一行 `CARAFE (failed run)` 的失败运行脏数据，已删除）。
4. **CARAFE 不要重跑**。它的问题是实现层面（unfold 中间张量把 8G 显存逼到 91%、速度降 40 倍），不是方法层面；在 A10 上虽然跑完了，但结果也不涨（-0.40），已双路径否证。
5. **训练中途 killed 的 run（如 `runs/interrupted/`）不许进主表**，只能当排障线索。
6. 不要把"多次运行里挑最好的一次"当结果。要重复就全部重复，取均值 + std。

---

## 7. 文件地图

| 路径 | 是什么 |
|---|---|
| `results/ablation_unified.csv` | **论文唯一引用表**（11 行 + 新实验），Δ 相对 seed1-3 均值 |
| `results/ablation.csv` | 训练脚本自动追加的原始账本，仅供内部核对 |
| `results/experiment_log.md` | 实验全过程日志：每个尝试的做法、数字、根因分析、决策（**接手第一件事读它**） |
| `results/baseline_dsw.csv` / `baseline_repeats.csv` | 基线 seed1/2/3 原始值与均值/std |
| `results/archive/baseline_local_seed0.csv` | 已归档的本地 seed0 旧基线（**不计入主口径**） |
| `src/tools/train_output_slot.py` | 输出槽实验驱动（`EXPERIMENTS` 已含 `p2_wiou` 条目） |
| `src/tools/train_reproduce.py` | 文献复现（TRACON / Inner-WIoU）驱动 |
| `src/models/yolov8s-spd-p2-wiou.yaml` | **本次实验的结构**：p2 版 + Inner-WIoU 两个损失键（已就位） |
| `src/models/yolov8s-spd-p2.yaml` | 定稿方案结构（SPDConv + P2 头） |
| `src/models/yolov8s-inner-wiou.yaml` | Inner-WIoU 损失开关的写法参考（exp13 用的就是它） |
| `server/setup.sh` / `server/smoke_test.py` | 环境一键配置 / 冒烟测试 |
| `server/patches/ultralytics/` | 8 个源码补丁（5 个模块 + `__init__` + `tasks.py` + `loss.py`） |
| `papers/underwater/TIBER-YOLO_Springer2026.pdf` | 复现对象（IMTAS 2026, DOI 10.1007/s44295-026-00111-9） |
| `HANDOFF.md` | 本文件 |

---

## 8. 接手后 10 分钟 checklist

1. 读 `results/experiment_log.md`（尤其"三、融合槽"与"输出槽级联对比"两节）。
2. 跑第 3.3 节的自检脚本 —— 确认 `nl=4 / stride=[4,8,16,32] / inner_wiou=True / 10.64M`。
3. 确认 `nvidia-smi` 显存 ≥16GB、`python -c "import torch;print(torch.__version__, torch.cuda.is_available())"` 正常。
4. 确认 `results/ablation_unified.csv` 仍是 11 行数据（别在上传/合并时被截断）。
5. 启动 `p2_wiou` 训练，挂后台，记下开始时间与 run 目录名。
6. 训练完按 3.5 判档、按 3.6 落盘三处。

**交付汇报模板**（结束后照着说）：

```
实验：YOLOv8s+SPDConv+P2+Inner-WIoU（runs/exp14_spd_p2_inner_wiou_yolov8s）
结果：mAP@50 85.xx / mAP@50:95 6x.xx / mAP@75 7x.xx / 扇贝 7x.xx / 参数 10.64M
Δ vs SPDConv+P2（85.85/68.08/75.45/70.52）：+x.xx / +x.xx / +x.xx / +x.xx
判定：A 采纳 / B 中性 / C 负结果 / D 边界需重复
落盘：ablation.csv ✅ / experiment_log.md ✅（Δ 已按 85.25 基准手工修正）/ ablation_unified.csv ✅（校验通过）
环境：<GPU 型号> · torch <ver> · ultralytics 8.4.228 · env_tag=<标签>
```
