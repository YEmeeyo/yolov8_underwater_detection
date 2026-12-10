# -*- coding: utf-8 -*-
"""BiFPN 加权特征融合模块（fast normalized fusion）—— 项目存档版。

本文件与 ultralytics/nn/modules/bifpn.py 内容一致，用于：
1. 论文写作时引用模块源码；
2. 环境重建后快速恢复自定义模块。

定位：YOLOv8 融合槽（颈部）模块，把 PAN 中的 Concat 替换为
      BiFPN 的可学习加权拼接（fast normalized fusion），
      让跨尺度特征按内容自适应加权，缓解跨层语义冲突。
来源：EfficientDet / BiFPN (CVPR 2020, arXiv:1911.09070)。
"""
import torch
import torch.nn as nn


class BiFPN_Concat(nn.Module):
    """BiFPN 加权拼接：输出通道 = 两输入通道之和，逐路可学习加权。"""

    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def forward(self, x):
        w = torch.relu(self.w)
        weight = w / (torch.sum(w) + self.epsilon)
        return torch.cat([x[0] * weight[0], x[1] * weight[1]], self.d)
