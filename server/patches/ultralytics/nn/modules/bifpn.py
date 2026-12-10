# -*- coding: utf-8 -*-
"""BiFPN 加权特征融合模块（fast normalized fusion）。

将 neck 中 Concat 的两路输入各自乘以一个可学习权重后拼接，
实现 EfficientDet / BiFPN 的跨尺度加权融合机制。

数学：weight_i = relu(w_i) / (sum(relu(w_j)) + eps)，输出 = concat([x0*w0, x1*w1])
来源：EfficientDet (CVPR 2020, arXiv:1911.09070)。
"""
import torch
import torch.nn as nn


class BiFPN_Concat(nn.Module):
    """BiFPN 加权拼接：输出通道 = 两输入通道之和，逐路可学习加权。"""

    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension
        # 两个输入各一个可学习权重，初始 1.0 -> relu 后 1 -> 归一化各 0.5
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def forward(self, x):
        w = torch.relu(self.w)
        weight = w / (torch.sum(w) + self.epsilon)
        return torch.cat([x[0] * weight[0], x[1] * weight[1]], self.d)
