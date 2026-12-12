# -*- coding: utf-8 -*-
"""Train and evaluate the three SPDConv output-slot ablations on DUO."""
import argparse
import csv
import os
from pathlib import Path

import yaml
from ultralytics import YOLO


BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data" / "duo.yaml"
SPD_YAML = BASE / "src" / "models" / "yolov8s-spd.yaml"
P2_YAML = BASE / "src" / "models" / "yolov8s-spd-p2.yaml"
P2_NOSPD_YAML = BASE / "src" / "models" / "yolov8s-p2.yaml"
P2_WIOU_YAML = BASE / "src" / "models" / "yolov8s-spd-p2-wiou.yaml"
WEIGHT = BASE / "yolov8s.pt"
PROJECT = BASE / "runs"
ABLATION_CSV = BASE / "results" / "ablation.csv"
LOG_PATH = BASE / "results" / "experiment_log.md"
CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
CSV_HEADER = [
    "method", "mAP50", "mAP50_95", "mAP75", "precision", "recall",
    "holothurian_AP50", "echinus_AP50", "scallop_AP50", "starfish_AP50",
    "params_M", "flops_G", "run_dir",
]
EXPERIMENTS = {
    "p2": {
        "method": "YOLOv8s+SPDConv+P2",
        "name": "exp5_spd_p2_yolov8s",
        "yaml": P2_YAML,
        "inner_ratio": None,
    },
    "inner": {
        "method": "YOLOv8s+SPDConv+Inner-CIoU",
        "name": "exp6_spd_inner_ciou_yolov8s",
        "yaml": SPD_YAML,
        "inner_ratio": 0.7,
    },
    "p2_inner": {
        "method": "YOLOv8s+SPDConv+P2+Inner-CIoU",
        "name": "exp7_spd_p2_inner_ciou_yolov8s",
        "yaml": P2_YAML,
        "inner_ratio": 0.7,
    },
    "p2_nospd": {
        "method": "YOLOv8s+P2",
        "name": "exp8_p2_yolov8s",
        "yaml": P2_NOSPD_YAML,
        "inner_ratio": None,
    },
    "p2_wiou": {
        "method": "YOLOv8s+SPDConv+P2+Inner-WIoU",
        "name": "exp14_spd_p2_inner_wiou_yolov8s",
        "yaml": P2_WIOU_YAML,
        "inner_ratio": None,  # 已写死在 yaml 内，勿再覆盖
    },
}


def model_config_path(key: str, experiment: dict) -> Path:
    path = experiment["yaml"]
    inner_ratio = experiment["inner_ratio"]
    if inner_ratio is None:
        return path
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["inner_iou_ratio"] = inner_ratio
    config_dir = PROJECT / "model_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    output = config_dir / f"{key}.yaml"
    with output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    return output


def evaluate(run_dir: Path) -> dict:
    model = YOLO(str(run_dir / "weights" / "best.pt"))
    metrics = model.val(data=str(DATA), imgsz=640, device=0, verbose=False)
    box = metrics.box
    return {
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "mAP75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_AP50": {
            name: float(box.ap50[index]) for index, name in enumerate(CLASS_NAMES)
        },
    }


def append_result(record: dict) -> None:
    ABLATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ABLATION_CSV.exists() or ABLATION_CSV.stat().st_size == 0
    with ABLATION_CSV.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def append_log(experiment: dict, metrics: dict, params_m: float, run_dir: Path) -> None:
    # 统一基准: YOLOv8s seed1-3 均值 (results/baseline_dsw.csv), 全项目唯一 Δ 基准。
    baseline = {"mAP50": 0.8525, "mAP50_95": 0.6774, "mAP75": 0.7526,
                "scallop_AP50": 0.6777}
    deltas = {
        "mAP50": metrics["mAP50"] - baseline["mAP50"],
        "mAP50_95": metrics["mAP50_95"] - baseline["mAP50_95"],
        "mAP75": metrics["mAP75"] - baseline["mAP75"],
        "scallop_AP50": metrics["per_class_AP50"]["scallop"] - baseline["scallop_AP50"],
    }
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"\n### {experiment['method']}\n\n")
        stream.write(
            "训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`。"
            f" Inner-CIoU ratio={experiment['inner_ratio'] or 'disabled'}。\n\n"
        )
        stream.write("| 指标 | 结果 | Δ 相对 YOLOv8s 基线（seed1-3 均值） |\n|---|---:|---:|\n")
        stream.write(f"| mAP@50 | {metrics['mAP50']:.2%} | {deltas['mAP50']:+.2%} |\n")
        stream.write(f"| mAP@50:95 | {metrics['mAP50_95']:.2%} | {deltas['mAP50_95']:+.2%} |\n")
        stream.write(f"| mAP@75 | {metrics['mAP75']:.2%} | {deltas['mAP75']:+.2%} |\n")
        stream.write(f"| 扇贝 AP@50 | {metrics['per_class_AP50']['scallop']:.2%} | "
                     f"{deltas['scallop_AP50']:+.2%} |\n\n")
        stream.write(f"参数量：{params_m:.2f}M。运行目录：`{run_dir}`。\n")


def run_experiment(key: str) -> None:
    experiment = EXPERIMENTS[key]
    model_yaml = model_config_path(key, experiment)
    model = YOLO(str(model_yaml)).load(str(WEIGHT))
    params_m = sum(parameter.numel() for parameter in model.model.parameters()) / 1e6

    model.train(
        data=str(DATA), project=str(PROJECT), name=experiment["name"],
        imgsz=640, epochs=150, batch=16, device=0, workers=4, seed=0,
    )

    run_dir = PROJECT / experiment["name"]
    metrics = evaluate(run_dir)
    record = {
        "method": experiment["method"],
        "mAP50": f"{metrics['mAP50']:.4f}",
        "mAP50_95": f"{metrics['mAP50_95']:.4f}",
        "mAP75": f"{metrics['mAP75']:.4f}",
        "precision": f"{metrics['precision']:.4f}",
        "recall": f"{metrics['recall']:.4f}",
        "params_M": f"{params_m:.2f}",
        "flops_G": "TBD",
        "run_dir": str(run_dir),
    }
    for name, ap in metrics["per_class_AP50"].items():
        record[f"{name}_AP50"] = f"{ap:.4f}"
    append_result(record)
    append_log(experiment, metrics, params_m, run_dir)
    print(f"{experiment['method']}: mAP50={record['mAP50']}, "
          f"mAP50-95={record['mAP50_95']}, mAP75={record['mAP75']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="all")
    args = parser.parse_args()
    for key in EXPERIMENTS if args.experiment == "all" else [args.experiment]:
        run_experiment(key)


if __name__ == "__main__":
    main()
