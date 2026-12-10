# -*- coding: utf-8 -*-
"""阶段 1：正式基线复现训练。

训练 YOLOv8s（主基线 / 改进对象）与 YOLOv8n（对照），统一配置，
把最终指标追加写入 results/baseline.csv。

统一配置（与文献主流口径一致，保证可比性）：
    imgsz=640, epochs=150, batch=16, seed=0, optimizer=默认(auto), workers=4
数据: data/duo.yaml（train=images/train, val=images/test —— DUO 官方两切分，
     test 兼作验证与最终评估，与 DUO 文献主流口径一致）

用法:
    python train_baseline.py             # 依次训练 yolov8n + yolov8s
    python train_baseline.py --model s   # 只训 yolov8s
    python train_baseline.py --model n   # 只训 yolov8n

Windows 下必须 if __name__ == '__main__' 保护（DataLoader 多进程 worker）。
若 8GB 显存 OOM，把 COMMON 里的 batch 改为 8 重跑。
"""
import argparse
import csv
import os

from ultralytics import YOLO

BASE = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection"
DATA = os.path.join(BASE, "data", "duo.yaml")
PROJ = os.path.join(BASE, "runs")
RESULT_CSV = os.path.join(BASE, "results", "baseline.csv")

# size -> (权重文件, 实验目录名, 显示名)
MODELS = {
    "n": ("yolov8n.pt", "exp0_baseline_yolov8n", "YOLOv8n"),
    "s": ("yolov8s.pt", "exp0_baseline_yolov8s", "YOLOv8s"),
}

# 统一训练配置（全程不变，保证可比性）
COMMON = dict(
    imgsz=640,
    epochs=150,
    batch=16,       # 8GB 显存若 OOM 改为 8
    device=0,       # RTX 5060
    workers=4,      # Windows 下需 main 保护
    seed=0,         # 主实验种子；显著性用 0/1/2（阶段 9）
    verbose=True,
)

CSV_HEADER = [
    "model", "epoch", "mAP50", "mAP50_95", "mAP75",
    "precision", "recall",
    "holothurian_AP50", "echinus_AP50", "scallop_AP50", "starfish_AP50",
    "run_dir",
]
CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]


def _read_last_results(run_dir: str) -> dict:
    """从训练目录 results.csv 读取最后一行核心指标。"""
    with open(os.path.join(run_dir, "results.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]
    return {
        "epoch": last["epoch"],
        "mAP50": last["metrics/mAP50(B)"],
        "mAP50_95": last["metrics/mAP50-95(B)"],
        "precision": last["metrics/precision(B)"],
        "recall": last["metrics/recall(B)"],
    }


def _val_best(run_dir: str) -> dict:
    """用 best.pt 做一次完整评估，提取全部报告指标（统一用 best.pt 口径）。"""
    best = os.path.join(run_dir, "weights", "best.pt")
    model = YOLO(best)
    metrics = model.val(data=DATA, imgsz=640, device=0, verbose=False)
    box = metrics.box
    out = {"mAP50": "NA", "mAP50_95": "NA", "mAP75": "NA",
           "precision": "NA", "recall": "NA", "per_class_AP50": {}}
    try:
        out["mAP50"] = f"{float(box.map50):.4f}"
        out["mAP50_95"] = f"{float(box.map):.4f}"
        out["mAP75"] = f"{float(box.map75):.4f}"
        out["precision"] = f"{float(box.mp):.4f}"
        out["recall"] = f"{float(box.mr):.4f}"
    except Exception:
        pass
    try:
        ap50 = box.ap50
        for i, c in enumerate(CLASS_NAMES):
            out["per_class_AP50"][c] = f"{float(ap50[i]):.4f}"
    except Exception:
        pass
    return out


def train_one(size: str) -> dict:
    weight, name, label = MODELS[size]
    model = YOLO(os.path.join(BASE, weight))
    model.train(data=DATA, project=PROJ, name=name, **COMMON)

    run_dir = os.path.join(PROJ, name)
    rec = _read_last_results(run_dir)
    extra = _val_best(run_dir)

    record = {
        "model": label,
        "epoch": rec["epoch"],
        "mAP50": extra["mAP50"],
        "mAP50_95": extra["mAP50_95"],
        "mAP75": extra["mAP75"],
        "precision": extra["precision"],
        "recall": extra["recall"],
        "run_dir": run_dir,
    }
    for c in CLASS_NAMES:
        record[f"{c}_AP50"] = extra["per_class_AP50"].get(c, "NA")
    return record


def append_csv(record: dict):
    os.makedirs(os.path.dirname(RESULT_CSV), exist_ok=True)
    need_header = not os.path.exists(RESULT_CSV)
    with open(RESULT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if need_header:
            w.writeheader()
        w.writerow(record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["n", "s", "ns", "sn"], default="ns",
                    help="训练哪个模型: n=YOLOv8n, s=YOLOv8s, ns=先 n 后 s")
    args = ap.parse_args()

    sizes = ["n", "s"] if args.model in ("ns", "sn") else [args.model]
    for size in sizes:
        label = MODELS[size][2]
        print(f"\n{'=' * 60}\n开始训练 {label} (150 epochs, batch=16)\n{'=' * 60}")
        record = train_one(size)
        append_csv(record)
        print(f"\n{label} 完成: mAP50={record['mAP50']}, "
              f"mAP50-95={record['mAP50_95']}, mAP75={record['mAP75']}, "
              f"P={record['precision']}, R={record['recall']}")
    print(f"\n结果已写入 {RESULT_CSV}")


if __name__ == "__main__":
    main()
