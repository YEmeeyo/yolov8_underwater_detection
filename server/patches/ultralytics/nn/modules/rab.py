# -*- coding: utf-8 -*-
"""RAB（Residual Attention Block / ResAM 残差注意力机制）。

结构：ECA 高效通道注意力 → SAM 空间注意力 → 残差连接。
定位：YOLOv8 表征槽（主干）模块，用于水下/降质场景的去噪与局部特征增强。
来源：海洋牧场海珍类生物目标检测（ResAM，中国海洋大学学报 2025 / 专利 CN118097393A）。
"""
import torch
from torch import nn

__all__ = ("RAB",)


class RAB(nn.Module):
    """残差注意力块：输入输出同通道，不改变特征图尺寸与通道数。

    因果链定位（表征槽）：主干每级 C2f 提取特征后，立即用 RAB 做
    "去噪 + 局部增强"，为颈部提供更干净的特征。
    """

    def __init__(self, c1, c2, k=3, sa_kernel=7):
        """初始化 RAB。

        Args:
            c1 (int): 输入通道数（= 输出通道数，注意力不改变通道）。
            c2 (int): 输出通道数（与 c1 相同，保留以兼容 parse_model 传参）。
            k (int): ECA 跨通道 1D 卷积核大小。
            sa_kernel (int): 空间注意力卷积核大小（3 或 7）。
        """
        super().__init__()
        # ECA 通道注意力：GAP → 跨通道 1D 卷积 → sigmoid
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.eca = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        # SAM 空间注意力：通道维 max+avg → concat → 卷积 → sigmoid
        self.sa = nn.Conv2d(2, 1, sa_kernel, padding=sa_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """前向：通道注意力 → 空间注意力 → 残差连接。"""
        identity = x
        # 通道注意力（ECA）
        y = self.gap(x)                         # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)     # (B, 1, C)
        y = self.eca(y)                         # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)   # (B, C, 1, 1)
        x = x * self.sigmoid(y)
        # 空间注意力（SAM）
        sa = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        x = x * self.sigmoid(self.sa(sa))
        # 残差连接
        return identity + x
