# -*- coding: utf-8 -*-
"""CARAFE（Content-Aware ReAssembly of FEatures）—— 项目存档版。

本文件与 ultralytics/nn/modules/carafe.py 内容一致，用于：
1. 论文写作时引用模块源码；
2. 环境重建后快速恢复自定义模块。

结构：核预测（1x1 压缩 + 内容编码 + PixelShuffle）→ 邻域 unfold → 加权重组。
定位：YOLOv8 融合槽（颈部）模块，替换 nn.Upsample 最近邻上采样，
      内容感知地保留小目标/细长目标细节。
来源：CARAFE (ICCV 2019, arXiv:1905.02188)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CARAFE(nn.Module):
    """CARAFE 上采样：输出通道 = 输入通道，空间放大 scale 倍。"""

    def __init__(self, c1, scale_factor=2, kernel_size=5, c_mid=64, encoder_kernel=3):
        super().__init__()
        self.scale = scale_factor
        self.k_up = kernel_size
        self.c_mid = min(c_mid, c1)

        self.encoder = nn.Sequential(
            nn.Conv2d(c1, self.c_mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                self.c_mid,
                (kernel_size * scale_factor) ** 2,
                encoder_kernel,
                padding=encoder_kernel // 2,
            ),
            nn.PixelShuffle(scale_factor),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        oh, ow = self.scale * h, self.scale * w

        kernel = self.encoder(x)
        kernel = F.softmax(kernel, dim=1)
        kernel = kernel.permute(0, 2, 3, 1).reshape(b, 1, oh * ow, self.k_up**2)

        x_unfold = F.unfold(x, self.k_up, padding=self.k_up // 2)
        x_unfold = x_unfold.view(b, c, self.k_up**2, h, w)
        x_unfold = x_unfold.reshape(b, c * self.k_up**2, h, w)
        x_unfold = F.interpolate(x_unfold, scale_factor=self.scale, mode="nearest")
        x_unfold = x_unfold.view(b, c, self.k_up**2, oh, ow)
        x_unfold = x_unfold.permute(0, 1, 3, 4, 2).reshape(b, c, oh * ow, self.k_up**2)

        out = (x_unfold * kernel).sum(dim=-1)
        return out.view(b, c, oh, ow)
