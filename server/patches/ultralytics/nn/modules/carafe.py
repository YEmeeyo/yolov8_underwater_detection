# -*- coding: utf-8 -*-
"""CARAFE（Content-Aware ReAssembly of FEatures）—— 内容感知特征重组上采样。

用"内容感知"的上采样替代最近邻插值：为每个输出位置动态预测一组重组核，
在大感受野内聚合上下文信息，再对邻域像素加权重组。相比最近邻插值的静态
上采样，能更好地保留小目标/细长目标的细节与语义。

来源：CARAFE: Content-Aware ReAssembly of FEatures (ICCV 2019, arXiv:1905.02188)
定位：YOLOv8 融合槽（颈部）模块，替换 head 中的 nn.Upsample 最近邻上采样。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CARAFE(nn.Module):
    """CARAFE 上采样：输出通道 = 输入通道，空间放大 scale 倍。

    参数:
        c1 (int): 输入通道数（输出通道与之相同）
        scale_factor (int): 上采样倍数，默认 2
        kernel_size (int): 重组核大小（邻域边长），默认 5
        c_mid (int): 核预测模块的中间压缩通道，默认 64
        encoder_kernel (int): 核预测模块的内容编码卷积核，默认 3
    """

    def __init__(self, c1, scale_factor=2, kernel_size=5, c_mid=64, encoder_kernel=3):
        super().__init__()
        self.scale = scale_factor
        self.k_up = kernel_size
        self.c_mid = min(c_mid, c1)  # 压缩通道不超过输入通道

        # 核预测模块：1x1 压缩 -> 内容编码 -> PixelShuffle 生成每个位置的重组核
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

        # 1. 预测每个输出位置的重组核，并在 k_up^2 维做 softmax 归一化
        kernel = self.encoder(x)  # (b, k_up^2, oh, ow)
        kernel = F.softmax(kernel, dim=1)
        kernel = kernel.permute(0, 2, 3, 1).reshape(b, 1, oh * ow, self.k_up**2)  # (b,1,OHW,k^2)

        # 2. unfold 提取每个输入位置的 k_up×k_up 邻域
        x_unfold = F.unfold(x, self.k_up, padding=self.k_up // 2)  # (b, c*k_up^2, h*w)
        x_unfold = x_unfold.view(b, c, self.k_up**2, h, w)
        x_unfold = x_unfold.reshape(b, c * self.k_up**2, h, w)
        # 把邻域信息 nearest 放大到输出分辨率（与重组核对齐）
        x_unfold = F.interpolate(x_unfold, scale_factor=self.scale, mode="nearest")  # (b, c*k^2, oh, ow)
        x_unfold = x_unfold.view(b, c, self.k_up**2, oh, ow)
        x_unfold = x_unfold.permute(0, 1, 3, 4, 2).reshape(b, c, oh * ow, self.k_up**2)  # (b,c,OHW,k^2)

        # 3. 内容感知加权重组
        out = (x_unfold * kernel).sum(dim=-1)  # (b, c, OHW)
        return out.view(b, c, oh, ow)
