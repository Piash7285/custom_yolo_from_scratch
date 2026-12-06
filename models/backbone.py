"""A small convolutional backbone with stride 8, 16, and 32 outputs."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import ConvBNAct, ResidualBlock, make_conv


def scaled_channels(channels: int, width_multiplier: float) -> int:
    """Scale channels while keeping them friendly to accelerator kernels."""
    return max(8, int(round(channels * width_multiplier / 8)) * 8)


class Backbone(nn.Module):
    def __init__(self, width_multiplier: float = 0.5, depth: int = 1) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        c32 = scaled_channels(32, width_multiplier)
        c64 = scaled_channels(64, width_multiplier)
        c128 = scaled_channels(128, width_multiplier)
        c256 = scaled_channels(256, width_multiplier)
        c512 = scaled_channels(512, width_multiplier)

        self.stem = ConvBNAct(3, c32, stride=2)
        self.stage2 = self._make_stage(c32, c64, depth)   # stride 4
        self.stage3 = self._make_stage(c64, c128, depth)  # stride 8
        self.stage4 = self._make_stage(c128, c256, depth) # stride 16
        self.stage5 = self._make_stage(c256, c512, depth) # stride 32
        self.out_channels = (c128, c256, c512)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, depth: int) -> nn.Sequential:
        layers: list[nn.Module] = [ConvBNAct(in_channels, out_channels, stride=2)]
        layers.extend(ResidualBlock(out_channels, out_channels) for _ in range(depth))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class FineScaleBackbone(nn.Module):
    """Compact backbone returning stride 4, 8, and 16 features for FSOCO."""

    def __init__(self, width_multiplier: float = 0.5, depth: int = 1,
                 input_channels: int = 3, conv_style: str = "standard") -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        c32 = scaled_channels(32, width_multiplier)
        c64 = scaled_channels(64, width_multiplier)
        c128 = scaled_channels(128, width_multiplier)
        c256 = scaled_channels(256, width_multiplier)
        if input_channels < 1:
            raise ValueError("input_channels must be positive")
        self.stem = make_conv(input_channels, c32, stride=2, style=conv_style)
        self.stage2 = self._make_stage(c32, c64, depth, conv_style)  # stride 4
        self.stage3 = self._make_stage(c64, c128, depth, conv_style)  # stride 8
        self.stage4 = self._make_stage(c128, c256, depth, conv_style)  # stride 16
        self.out_channels = (c64, c128, c256)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, depth: int, conv_style: str) -> nn.Sequential:
        layers: list[nn.Module] = [make_conv(in_channels, out_channels, stride=2, style=conv_style)]
        layers.extend(ResidualBlock(out_channels, out_channels, conv_style) for _ in range(depth))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        p2 = self.stage2(x)
        p3 = self.stage3(p2)
        p4 = self.stage4(p3)
        return p2, p3, p4
