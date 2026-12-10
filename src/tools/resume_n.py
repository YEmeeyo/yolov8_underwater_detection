# -*- coding: utf-8 -*-
"""断点续训：从 last.pt 继续训练 YOLOv8n 剩余 epoch（53 -> 150）。

用法: python resume_n.py
resume=True 会自动读取 last.pt 内保存的训练配置（epochs=150 等），
从上次中断的 epoch 继续，不新建实验目录、results.csv 继续追加。
"""
from ultralytics import YOLO

LAST = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/runs/exp0_baseline_yolov8n/weights/last.pt"


def main():
    model = YOLO(LAST)
    model.train(resume=True)


if __name__ == "__main__":
    main()
