"""The initial YOLO-inspired Nano detector."""

from __future__ import annotations

import torch
from torch import nn

from .backbone import Backbone, FineScaleBackbone
from .head import DetectionHead, FSOCOTrainingHead
from .neck import FeaturePyramid


class NanoDetector(nn.Module):
    """Scratch-initialized detector with three anchor-free prediction scales.

    The outputs are raw logits. A later decoder will convert the first
    ``4 * reg_max`` channels to box coordinates and score class logits.
    """

    strides = (8, 16, 32)

    def __init__(
        self,
        num_classes: int = 80,
        width_multiplier: float = 0.5,
        depth: int = 1,
        neck_channels: int = 128,
        reg_max: int = 16,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.backbone = Backbone(width_multiplier=width_multiplier, depth=depth)
        self.neck = FeaturePyramid(self.backbone.out_channels, channels=neck_channels)
        self.head = DetectionHead(neck_channels, num_classes, reg_max)

    @property
    def output_channels(self) -> int:
        return 4 * self.reg_max + self.num_classes

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch, 3, height, width]")
        if images.shape[-2] % 32 or images.shape[-1] % 32:
            raise ValueError("image height and width must be divisible by 32")
        return self.head(self.neck(self.backbone(images)))


class FSOCOConeDetector(nn.Module):
    """Single-class, scratch-initialized detector for small FSOCO cones.

    It predicts at strides 4, 8, and 16; stride 32 is omitted. Input dimensions
    stay aligned to 32 to keep all feature-pyramid joins exact.
    """

    strides = (4, 8, 16)

    def __init__(
        self,
        width_multiplier: float = 0.5,
        depth: int = 1,
        neck_channels: int = 64,
        reg_max: int = 1,
        input_channels: int = 3,
        conv_style: str = "standard",
    ) -> None:
        super().__init__()
        self.num_classes = 1
        self.reg_max = reg_max
        self.input_channels = input_channels
        self.conv_style = conv_style
        self.backbone = FineScaleBackbone(
            width_multiplier=width_multiplier, depth=depth,
            input_channels=input_channels, conv_style=conv_style,
        )
        self.neck = FeaturePyramid(self.backbone.out_channels, channels=neck_channels, conv_style=conv_style)
        self.head = FSOCOTrainingHead(neck_channels, num_classes=1, reg_max=reg_max, conv_style=conv_style)

    @property
    def output_channels(self) -> int:
        return self.head.output_channels

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if images.ndim != 4 or images.shape[1] != self.input_channels:
            raise ValueError(f"images must have shape [batch, {self.input_channels}, height, width]")
        if images.shape[-2] % 32 or images.shape[-1] % 32:
            raise ValueError("image height and width must be divisible by 32")
        return self.head(self.neck(self.backbone(images)))
