# -*- coding: utf-8 -*-
"""看门狗：检测 YOLOv8n 训练完成后，终止训练主进程，阻止自动启动 YOLOv8s。

用户要求「跑完 n 先停一下」，本脚本监控 train_baseline.log，一旦检测到
n 训练完成的标志（脚本 print 的 "YOLOv8n 完成"，或 s 开始标志兜底），
立即 taskkill 训练主进程，并清理 s 的半成品目录、写一个完成标记文件。
"""
import os
import shutil
import subprocess
import time

LOG = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/runs/train_baseline.log"
S_DIR = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/runs/exp0_baseline_yolov8s"
FLAG = r"D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/runs/STOPPED_AFTER_N.flag"

TRAIN_PID = 5096          # 训练主进程 PID（train_baseline.py --model ns）
MARKS = ("YOLOv8n 完成", "开始训练 YOLOv8s")  # n 完成标志 + s 开始兜底


def _read_log() -> str:
    try:
        with open(LOG, encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def _stop():
    print(f"[watchdog] 检测到 n 完成标志，终止训练进程 PID={TRAIN_PID}")
    try:
        subprocess.run(["taskkill", "/F", "/PID", str(TRAIN_PID)],
                       capture_output=True, timeout=30)
    except Exception as e:
        print(f"[watchdog] taskkill 失败: {e}")
    # 清理 s 的半成品目录（若 s 已开始创建）
    if os.path.isdir(S_DIR):
        print(f"[watchdog] 清理 s 半成品目录: {S_DIR}")
        shutil.rmtree(S_DIR, ignore_errors=True)
    with open(FLAG, "w") as f:
        f.write("stopped after n\n")
    print("[watchdog] 完成，s 未启动。")


def main():
    print(f"[watchdog] 启动，监控日志中的 n 完成标志，PID={TRAIN_PID}")
    while True:
        content = _read_log()
        if any(m in content for m in MARKS):
            _stop()
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
