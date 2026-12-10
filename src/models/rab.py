# -*- coding: utf-8 -*-
"""RAB（Residual Attention Block / ResAM 残差注意力机制）—— 项目存档版。

本文件与 ultralytics/nn/modules/rab.py 内容一致，用于：
1. 论文写作时引用模块源码；
2. 环境重建后快速恢复自定义模块。

结构：ECA 高效通道注意力 → SAM 空间注意力 → 残差连接。
定位：YOLOv8 表征槽（主干）模块，水下/降质场景去噪 + 局部特征增强。
来源：海洋牧场海珍类生物目标检测（ResAM，中国海洋大学学报 2025 / 专利 CN118097393A）。
"""
import torch
from torch import nn


class RAB(nn.Module):
    """残差注意力块：输入输出同通道，不改变特征图尺寸与通道数。"""

    def __init__(self, c1, c2, k=3, sa_kernel=7):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.eca = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sa = nn.Conv2d(2, 1, sa_kernel, padding=sa_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x
        # 通道注意力（ECA）
        y = self.gap(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.eca(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        x = x * self.sigmoid(y)
        # 空间注意力（SAM）
        sa = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        x = x * self.sigmoid(self.sa(sa))
        # 残差连接
        return identity + x
