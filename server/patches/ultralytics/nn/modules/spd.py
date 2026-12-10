# -*- coding: utf-8 -*-
"""SPDConv（Space-to-Depth Convolution）—— 空间到深度卷积。

用"空间到深度重排 + 非步长 1×1 卷积"替代 stride=2 的普通卷积下采样：
在把分辨率降到 1/2 的同时，将 2×2 局部块的 4 个像素完整折叠进通道维
（通道 ×4），实现零信息丢失的下采样，避免小目标细节在浅层就被丢弃。

来源：SPD-Conv（No More Strided Convolutions or Pooling, arXiv:2208.03641, 2022）
定位：YOLOv8 表征槽（主干）模块，替换 stem 的 stride=2 卷积。
"""
import torch
from torch import nn


class SPDConv(nn.Module):
    """SPD-Conv：space-to-depth（scale=2，通道 ×4）+ 非步长卷积。

    参数:
        c1 (int): 输入通道数
        c2 (int): 输出通道数
        k (int): 卷积核大小，默认 1
        s (int): 卷积步长，必须为 1（下采样由 space-to-depth 完成）
    """

    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        if s != 1:
            raise ValueError(f"SPDConv 的卷积步长必须为 1，收到 s={s}")
        c1 = c1 * 4  # space-to-depth 后通道变为 4 倍
        self.conv = nn.Conv2d(c1, c2, k, s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        # space-to-depth：把 2×2 局部块拆成 4 个子图，沿通道维拼接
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
