# -*- coding: utf-8 -*-
"""Repeat the YOLOv8s baseline with independent seeds and output directories."""
import csv
import argparse
from pathlib import Path

from ultralytics import YOLO


BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data" / "duo.yaml"
PROJECT = BASE / "runs"
RESULT_CSV = BASE / "results" / "baseline_repeats.csv"
CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
CSV_HEADER = [
    "model", "seed", "epochs", "mAP50", "mAP50_95", "mAP75", "precision",
    "recall", "holothurian_AP50", "echinus_AP50", "scallop_AP50",
    "starfish_AP50", "params_M", "run_dir",
]


def train_seed(seed: int, run_name: str | None = None) -> None:
        run_name = run_name or f"exp{8 + seed}_baseline_yolov8s_seed{seed}"
        model = YOLO(str(BASE / "yolov8s.pt"))
        model.train(
            data=str(DATA), project=str(PROJECT), name=run_name,
            imgsz=640, epochs=150, batch=16, device=0, workers=4, seed=seed,
        )

        run_dir = PROJECT / run_name
        best = YOLO(str(run_dir / "weights" / "best.pt"))
        params_m = sum(parameter.numel() for parameter in best.model.parameters()) / 1e6
        metrics = best.val(data=str(DATA), imgsz=640, device=0, verbose=False)
        box = metrics.box
        record = {
            "model": "YOLOv8s",
            "seed": seed,
            "epochs": 150,
            "mAP50": f"{float(box.map50):.4f}",
            "mAP50_95": f"{float(box.map):.4f}",
            "mAP75": f"{float(box.map75):.4f}",
            "precision": f"{float(box.mp):.4f}",
            "recall": f"{float(box.mr):.4f}",
            "params_M": f"{params_m:.2f}",
            "run_dir": str(run_dir),
        }
        for index, class_name in enumerate(CLASS_NAMES):
            record[f"{class_name}_AP50"] = f"{float(box.ap50[index]):.4f}"

        write_header = not RESULT_CSV.exists() or RESULT_CSV.stat().st_size == 0
        with RESULT_CSV.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_HEADER)
            if write_header:
                writer.writeheader()
            writer.writerow(record)
        print(
            f"seed={seed}: mAP50={record['mAP50']}, "
            f"mAP50-95={record['mAP50_95']}, mAP75={record['mAP75']}, "
            f"P={record['precision']}, R={record['recall']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), action="append")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    for seed in args.seed or (1, 2, 3):
        train_seed(seed, args.run_name)


if __name__ == "__main__":
    main()
