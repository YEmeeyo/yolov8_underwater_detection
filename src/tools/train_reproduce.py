# -*- coding: utf-8 -*-
"""Train and evaluate the two TIBER-YOLO component reproductions."""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data" / "duo.yaml"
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
PAPER_BASELINE_MAP50 = 0.857
REPRODUCTION_THRESHOLD = 0.008
EXPERIMENTS = {
    "tracon": {
        "method": "YOLOv8s+TRACON",
        "name": "exp12_tracon_yolov8s",
        "yaml": BASE / "src" / "models" / "yolov8s-tracon.yaml",
        "detail": "Backbone C2f stages replaced by C2f-TRACON, following TIBER-YOLO Fig. 5.",
    },
    "inner_wiou": {
        "method": "YOLOv8s+Inner-WIoU",
        "name": "exp13_inner_wiou_yolov8s",
        "yaml": BASE / "src" / "models" / "yolov8s-inner-wiou.yaml",
        "detail": (
            "Standard YOLOv8s with Inner-WIoU Eq. (14), inner_ratio=0.7, "
            "WIoU-v3 alpha=1.7, delta=2.7, momentum=0.01."
        ),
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


def append_log(experiment: dict, metrics, params_m: float, run_dir: Path) -> None:
    map50 = float(metrics.box.map50)
    delta = map50 - PAPER_BASELINE_MAP50
    passed = delta >= REPRODUCTION_THRESHOLD
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"\n### {experiment['method']} 组件复现\n\n")
        stream.write(
            "训练配置：`imgsz=640 / epochs=150 / batch=16 / seed=0 / workers=4`，"
            "预训练权重为项目根目录 `yolov8s.pt`，优化器使用 Ultralytics auto。\n\n"
        )
        stream.write(f"结构与损失：{experiment['detail']}\n\n")
        stream.write("| 指标 | 结果 |\n|---|---:|\n")
        stream.write(f"| mAP@50 | {map50:.2%} |\n")
        stream.write(f"| mAP@50:95 | {float(metrics.box.map):.2%} |\n")
        stream.write(f"| mAP@75 | {float(metrics.box.map75):.2%} |\n")
        stream.write(f"| Precision | {float(metrics.box.mp):.2%} |\n")
        stream.write(f"| Recall | {float(metrics.box.mr):.2%} |\n")
        for index, class_name in enumerate(CLASS_NAMES):
            stream.write(f"| {class_name} AP@50 | {float(metrics.box.ap50[index]):.2%} |\n")
        stream.write(f"| 参数量 | {params_m:.2f}M |\n\n")
        stream.write(
            f"相对 TIBER 论文 DUO YOLOv8s 基线 85.70% 的 mAP@50 变化为 "
            f"{delta * 100:+.2f}pp，复现阈值（+0.80pp）{'达到' if passed else '未达到'}。\n\n"
        )
        if not passed:
            stream.write(
                "实现核对：代码按论文 Fig. 5 与 Eq. (14) 复现，RFAConv/WIoU-v3/Inner-IoU "
            "分别对照其组件官方仓库。RFAConv 官方仓库当前没有 Detection/YOLOv8 源码目录，"
            "其 YOLOv8n.yaml 使用 NovelConv；本复现按要求从同仓库 Detection/YOLOv5/models/common.py "
            "取 RFAConv，并按 TIBER Fig. 5 拼装。TIBER 报告环境为 PyTorch 2.1.0、RTX 4090，"
            "本项目使用 PyTorch 2.3.1+cu121、NVIDIA A10；DUO 划分和 640 输入一致。"
            "Inner-WIoU 使用论文 Eq. (14)，即 WIoU-v3 + IoU - Inner-IoU；这与任务描述中直接以 "
            "r·R·L_IoU 替换回归项的简写不同。\n\n"
            )
        stream.write(f"运行目录：`{run_dir}`。\n")


def run_experiment(key: str) -> None:
    experiment = EXPERIMENTS[key]
    model = YOLO(str(experiment["yaml"])).load(str(WEIGHT))
    params_m = sum(parameter.numel() for parameter in model.model.parameters()) / 1e6
    model.train(
        data=str(DATA),
        project=str(PROJECT),
        name=experiment["name"],
        imgsz=640,
        epochs=150,
        batch=16,
        device=0,
        workers=4,
        seed=0,
    )

    run_dir = PROJECT / experiment["name"]
    best = YOLO(str(run_dir / "weights" / "best.pt"))
    metrics = best.val(data=str(DATA), imgsz=640, device=0, verbose=False)
    record = {
        "method": experiment["method"],
        "mAP50": f"{float(metrics.box.map50):.4f}",
        "mAP50_95": f"{float(metrics.box.map):.4f}",
        "mAP75": f"{float(metrics.box.map75):.4f}",
        "precision": f"{float(metrics.box.mp):.4f}",
        "recall": f"{float(metrics.box.mr):.4f}",
        "params_M": f"{params_m:.2f}",
        "flops_G": "TBD",
        "run_dir": str(run_dir),
    }
    for index, class_name in enumerate(CLASS_NAMES):
        record[f"{class_name}_AP50"] = f"{float(metrics.box.ap50[index]):.4f}"
    append_result(record)
    append_log(experiment, metrics, params_m, run_dir)
    delta = float(metrics.box.map50) - PAPER_BASELINE_MAP50
    print(
        f"{experiment['method']}: mAP50={record['mAP50']}, "
        f"mAP50-95={record['mAP50_95']}, delta_vs_85.7={delta * 100:+.2f}pp"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="all")
    args = parser.parse_args()
    keys = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    for key in keys:
        run_experiment(key)


if __name__ == "__main__":
    main()
