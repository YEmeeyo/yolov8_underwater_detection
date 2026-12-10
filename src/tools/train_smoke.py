# -*- coding: utf-8 -*-
"""YOLOv8n 基线冒烟训练 —— 验证项目可行性。

目的：跑通 数据 -> 训练 -> 评估 完整链路，拿到首个 mAP 数字。
Windows 下必须用 if __name__ == '__main__' 保护（DataLoader 多进程 worker）。
用法: python train_smoke.py
"""
from ultralytics import YOLO

DATA = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/data/duo.yaml"
PROJ = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/runs"
WEIGHTS = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/yolov8n.pt"


def main():
    model = YOLO(WEIGHTS)
    model.train(
        data=DATA,
        epochs=5,
        imgsz=640,
        batch=16,
        device=0,        # RTX 5060
        workers=4,       # Windows 下需 main 保护，4 个 worker 足够
        project=PROJ,
        name="smoke_yolov8n",
        seed=0,
        verbose=True,
    )
    print("=" * 60)
    print("冒烟训练完成，指标见 runs/smoke_yolov8n/results.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
