"""Reusable neural-network building blocks."""

from __future__ import annotations

import torch
from torch import nn


class ConvBNAct(nn.Module):
    """A convolution followed by batch normalization and SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DepthwiseSeparableConvBNAct(nn.Module):
    """Depthwise spatial convolution followed by pointwise channel mixing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.depthwise = ConvBNAct(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, groups=in_channels,
        )
        self.pointwise = ConvBNAct(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


def make_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    style: str = "standard",
) -> nn.Module:
    """Create a standard or depthwise-separable Conv-BN-SiLU block."""
    if style == "standard":
        return ConvBNAct(in_channels, out_channels, kernel_size, stride)
    if style == "depthwise_separable":
        return DepthwiseSeparableConvBNAct(in_channels, out_channels, kernel_size, stride)
    raise ValueError(f"Unknown convolution style: {style!r}")


class ResidualBlock(nn.Module):
    """A compact residual block used after each downsampling stage."""

    def __init__(self, in_channels: int, out_channels: int, conv_style: str = "standard") -> None:
        super().__init__()
        self.body = nn.Sequential(
            make_conv(in_channels, out_channels, kernel_size=1, style=conv_style),
            make_conv(out_channels, out_channels, kernel_size=3, style=conv_style),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else make_conv(in_channels, out_channels, kernel_size=1, style=conv_style)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)
