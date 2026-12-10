# -*- coding: utf-8 -*-
"""阶段 2：表征槽改造（尝试 2）—— YOLOv8s + SPDConv 训练与消融汇总。

用 SPDConv（space-to-depth）替换主干 stem 的 stride=2 卷积，保留小目标细节。
配置与基线完全一致（imgsz=640, epochs=150, batch=16, seed=0）。
加载 yolov8s.pt 预训练权重（SPDConv stem 层结构变化无法迁移，随机初始化，其余层迁移），
训练完用 best.pt 评估，汇总写入 results/ablation.csv。

用法: python train_spd.py
"""
import os
import csv

import torch
from ultralytics import YOLO

BASE = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection"
DATA = os.path.join(BASE, "data", "duo.yaml")
YAML = os.path.join(BASE, "src", "models", "yolov8s-spd.yaml")
WEIGHT = os.path.join(BASE, "yolov8s.pt")
PROJ = os.path.join(BASE, "runs")
NAME = "exp2_spd_yolov8s"
RESULT_CSV = os.path.join(BASE, "results", "ablation.csv")

CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
CSV_HEADER = [
    "method", "mAP50", "mAP50_95", "mAP75", "precision", "recall",
    "holothurian_AP50", "echinus_AP50", "scallop_AP50", "starfish_AP50",
    "params_M", "flops_G", "run_dir",
]


def count_params(model) -> float:
    """返回参数量（百万）。"""
    return sum(p.numel() for p in model.parameters()) / 1e6


def val_best(run_dir: str) -> dict:
    """用 best.pt 做完整评估，提取全部报告指标（与 baseline 同口径）。"""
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
    except Exception as e:
        print(f"[warn] 提取总体指标失败: {e}")
    try:
        ap50 = box.ap50
        for i, c in enumerate(CLASS_NAMES):
            out["per_class_AP50"][c] = f"{float(ap50[i]):.4f}"
    except Exception as e:
        print(f"[warn] 提取每类 AP50 失败: {e}")
    return out


def append_csv(record: dict):
    os.makedirs(os.path.dirname(RESULT_CSV), exist_ok=True)
    need_header = not os.path.exists(RESULT_CSV)
    with open(RESULT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if need_header:
            w.writeheader()
        w.writerow(record)


def main():
    print(f"{'=' * 60}\n开始训练 YOLOv8s + SPDConv（150 epochs, batch=16）\n{'=' * 60}")
    model = YOLO(YAML).load(WEIGHT)
    params_m = count_params(model.model)

    model.train(
        data=DATA, project=PROJ, name=NAME,
        imgsz=640, epochs=150, batch=16, device=0, workers=4, seed=0,
    )

    run_dir = os.path.join(PROJ, NAME)
    extra = val_best(run_dir)

    record = {
        "method": "YOLOv8s+SPDConv",
        "mAP50": extra["mAP50"],
        "mAP50_95": extra["mAP50_95"],
        "mAP75": extra["mAP75"],
        "precision": extra["precision"],
        "recall": extra["recall"],
        "params_M": f"{params_m:.2f}",
        "flops_G": "TBD",
        "run_dir": run_dir,
    }
    for c in CLASS_NAMES:
        record[f"{c}_AP50"] = extra["per_class_AP50"].get(c, "NA")

    append_csv(record)
    print(f"\nYOLOv8s+SPDConv 完成: mAP50={record['mAP50']}, mAP50-95={record['mAP50_95']}, "
          f"mAP75={record['mAP75']}, Params={record['params_M']}M")
    print(f"结果已写入 {RESULT_CSV}")


if __name__ == "__main__":
    main()
