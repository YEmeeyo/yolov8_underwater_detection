# -*- coding: utf-8 -*-
"""服务器冒烟测试：验证 CUDA / 自定义模块 / 模型构建 / 前向推理 / 数据路径。

在正式训练前先跑一遍，确认环境无误，避免白跑 150 epoch。
用法: python server/smoke_test.py
"""
import os

import torch
from ultralytics import YOLO

# 项目根目录（本文件位于 server/ 下，上一级即项目根）
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    # 1. CUDA 检查
    assert torch.cuda.is_available(), "CUDA 不可用，请检查 GPU 驱动/镜像！"
    print(f"[OK] torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")

    # 2. 自定义模块导入检查
    from ultralytics.nn.modules.spd import SPDConv
    from ultralytics.nn.modules.bifpn import BiFPN_Concat
    print("[OK] SPDConv / BiFPN_Concat 已注册")

    # 3. 模型构建检查（SPDConv + BiFPN 级联 yaml）
    yaml = os.path.join(BASE, "src", "models", "yolov8s-spd-bifpn.yaml")
    model = YOLO(yaml)
    print("[OK] 模型构建成功（自定义模块被 parse_model 识别）")

    # 4. 单图前向推理（eval 模式，稳）
    model.model.eval()
    with torch.no_grad():
        out = model.model(torch.randn(1, 3, 640, 640).cuda())
    print("[OK] 单图前向推理通过")

    # 5. CUDA 反向传播检查
    w = torch.randn(1, 3, 640, 640, device="cuda", requires_grad=True)
    w.sum().backward()
    print("[OK] CUDA 反向传播通过")

    # 6. 数据路径检查
    duo = os.path.join(BASE, "data", "duo.yaml")
    assert os.path.exists(duo), "data/duo.yaml 不存在！"
    train_img = os.path.join(BASE, "data", "DUO", "images", "train")
    assert os.path.isdir(train_img), f"训练图目录不存在: {train_img}"
    print("[OK] 数据配置与训练图目录存在")

    print("\n冒烟测试全部通过，可以正式训练了。")


if __name__ == "__main__":
    main()
