# -*- coding: utf-8 -*-
"""TIBER-YOLO C2f-TRACON, based on the cited component implementations.

RFAConv is adapted from Liuchen1997/RFAConv, Detection/YOLOv5/models/common.py
(official repository revision df71c1a6235148b6cfb05d8ebb83fe529bcaa08b).
The RFTA_Bottleneck and C2f-style TRACON layout follow TIBER-YOLO Fig. 5.
Triplet attention follows the three-branch C-H, C-W, and H-W design in
Misra et al., arXiv:2010.03045, with the Conv-BN-SiLU block in TIBER Fig. 4.
"""
import torch
from torch import nn

from ultralytics.nn.modules import Conv


class RFAConv(nn.Module):
    """Official receptive-field attention convolution for stride one bottlenecks."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        if stride != 1:
            raise ValueError("TRACON RFAConv uses stride=1 to preserve bottleneck resolution")
        self.kernel_size = kernel_size
        self.get_weight = nn.Sequential(
            nn.AvgPool2d(kernel_size, padding=kernel_size // 2, stride=stride),
            nn.Conv2d(in_channels, in_channels * kernel_size**2, 1, groups=in_channels, bias=False),
        )
        self.generate_feature = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels * kernel_size**2,
                kernel_size,
                padding=kernel_size // 2,
                stride=stride,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels * kernel_size**2),
            nn.ReLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=kernel_size),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[:2]
        kernel_size = self.kernel_size
        weight = self.get_weight(x)
        height, width = weight.shape[-2:]
        weight = weight.reshape(batch, channels, kernel_size**2, height, width).softmax(dim=2)
        feature = self.generate_feature(x).reshape(batch, channels, kernel_size**2, height, width)
        feature = feature * weight
        feature = feature.reshape(batch, channels, kernel_size, kernel_size, height, width)
        feature = feature.permute(0, 1, 4, 2, 5, 3).reshape(
            batch, channels, height * kernel_size, width * kernel_size
        )
        return self.conv(feature)


class ZPool(nn.Module):
    """Concatenate channel-wise maximum and mean, as in triplet attention."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)), dim=1)


class AttentionGate(nn.Module):
    """One pairwise triplet-attention branch."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.compress = ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.act = nn.SiLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.sigmoid(self.act(self.bn(self.conv(self.compress(x)))))
        return x * attention


class TripletAttention(nn.Module):
    """Parallel C-H, C-W, and H-W attention branches."""

    def __init__(self):
        super().__init__()
        self.channel_width = AttentionGate()
        self.channel_height = AttentionGate()
        self.height_width = AttentionGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_width = self.channel_width(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        channel_height = self.channel_height(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        height_width = self.height_width(x)
        return (channel_height + channel_width + height_width) / 3


class RFTA_Bottleneck(nn.Module):
    """Conv, RFAConv, and triplet attention with the C2f bottleneck shortcut."""

    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = Conv(channels, channels, 3, 1)
        self.rfaconv = RFAConv(channels, channels, kernel_size=3, stride=1)
        self.triplet_attention = TripletAttention()
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.triplet_attention(self.rfaconv(self.cv1(x)))
        return x + y if self.add else y


class TRACON(nn.Module):
    """C2f split-transform-concatenate block with RFTA bottlenecks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        if g != 1:
            raise ValueError("TRACON does not use grouped RFTA bottlenecks")
        hidden_channels = int(c2 * e)
        self.c = hidden_channels
        self.cv1 = Conv(c1, 2 * hidden_channels, 1, 1)
        self.cv2 = Conv((2 + n) * hidden_channels, c2, 1)
        self.m = nn.ModuleList(RFTA_Bottleneck(hidden_channels, shortcut) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            y.append(block(y[-1]))
        return self.cv2(torch.cat(y, dim=1))
