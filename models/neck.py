"""Feature pyramid and path aggregation neck."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvBNAct


class FeaturePyramid(nn.Module):
    """Fuse backbone features from coarse to fine, then fine to coarse."""

    def __init__(self, in_channels: tuple[int, int, int], channels: int = 128) -> None:
        super().__init__()
        c3, c4, c5 = in_channels
        self.reduce5 = ConvBNAct(c5, channels, kernel_size=1)
        self.reduce4 = ConvBNAct(c4, channels, kernel_size=1)
        self.reduce3 = ConvBNAct(c3, channels, kernel_size=1)
        self.fuse4 = ConvBNAct(channels * 2, channels)
        self.fuse3 = ConvBNAct(channels * 2, channels)
        self.down3 = ConvBNAct(channels, channels, stride=2)
        self.pan4 = ConvBNAct(channels * 2, channels)
        self.down4 = ConvBNAct(channels, channels, stride=2)
        self.pan5 = ConvBNAct(channels * 2, channels)

    def forward(
        self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3, p4, p5 = features
        n5 = self.reduce5(p5)
        n4 = self.fuse4(torch.cat((self.reduce4(p4), F.interpolate(n5, size=p4.shape[-2:], mode="nearest")), dim=1))
        n3 = self.fuse3(torch.cat((self.reduce3(p3), F.interpolate(n4, size=p3.shape[-2:], mode="nearest")), dim=1))
        o4 = self.pan4(torch.cat((n4, self.down3(n3)), dim=1))
        o5 = self.pan5(torch.cat((n5, self.down4(o4)), dim=1))
        return n3, o4, o5
