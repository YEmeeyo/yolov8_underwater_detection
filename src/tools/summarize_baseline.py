# -*- coding: utf-8 -*-
"""从某个训练目录提取 best.pt 的完整指标，追加写入 results/baseline.csv。

用途：断点续训（resume）绕过了 train_baseline.py 的自动汇总，用本脚本补全。
     n/s 训练目录都可以复用。

用法:
    python summarize_baseline.py --run_dir runs/exp0_baseline_yolov8n --model YOLOv8n
"""
import argparse
import os

from train_baseline import _read_last_results, _val_best, append_csv, CLASS_NAMES

BASE = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    run_dir = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(BASE, args.run_dir)
    rec = _read_last_results(run_dir)
    extra = _val_best(run_dir)

    record = {
        "model": args.model,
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

    append_csv(record)
    print("\n已写入 baseline.csv:")
    for k, v in record.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
