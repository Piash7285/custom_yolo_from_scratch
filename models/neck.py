"""Feature pyramid and path aggregation neck."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import make_conv


class FeaturePyramid(nn.Module):
    """Fuse backbone features from coarse to fine, then fine to coarse."""

    def __init__(self, in_channels: tuple[int, int, int], channels: int = 128,
                 conv_style: str = "standard") -> None:
        super().__init__()
        c3, c4, c5 = in_channels
        self.reduce5 = make_conv(c5, channels, kernel_size=1, style=conv_style)
        self.reduce4 = make_conv(c4, channels, kernel_size=1, style=conv_style)
        self.reduce3 = make_conv(c3, channels, kernel_size=1, style=conv_style)
        self.fuse4 = make_conv(channels * 2, channels, style=conv_style)
        self.fuse3 = make_conv(channels * 2, channels, style=conv_style)
        self.down3 = make_conv(channels, channels, stride=2, style=conv_style)
        self.pan4 = make_conv(channels * 2, channels, style=conv_style)
        self.down4 = make_conv(channels, channels, stride=2, style=conv_style)
        self.pan5 = make_conv(channels * 2, channels, style=conv_style)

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
