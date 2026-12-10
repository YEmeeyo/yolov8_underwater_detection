# -*- coding: utf-8 -*-
"""SPDConv（Space-to-Depth Convolution）—— 项目存档版。

本文件与 ultralytics/nn/modules/spd.py 内容一致，用于：
1. 论文写作时引用模块源码；
2. 环境重建后快速恢复自定义模块。

结构：space-to-depth 重排（2×2 拆 4 子图，通道 ×4）→ 非步长 1×1 卷积。
定位：YOLOv8 表征槽（主干）模块，替换 stem 的 stride=2 卷积，
      在下采样时保留小目标细节（零信息丢失）。
来源：SPD-Conv（arXiv:2208.03641, 2022）。
"""
import torch
from torch import nn


class SPDConv(nn.Module):
    """SPD-Conv：space-to-depth（scale=2，通道 ×4）+ 非步长卷积。"""

    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        if s != 1:
            raise ValueError(f"SPDConv 的卷积步长必须为 1，收到 s={s}")
        c1 = c1 * 4
        self.conv = nn.Conv2d(c1, c2, k, s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        x = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )
        return self.act(self.bn(self.conv(x)))
