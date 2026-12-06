"""Anchor-free detection head."""

from __future__ import annotations

import math

import torch
from torch import nn

from .blocks import ConvBNAct, make_conv


class DetectionHead(nn.Module):
    """Emit box-distribution and class logits for every feature-pyramid scale."""

    def __init__(self, channels: int, num_classes: int, reg_max: int = 16) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if reg_max < 1:
            raise ValueError("reg_max must be positive")
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.stems = nn.ModuleList(ConvBNAct(channels, channels) for _ in range(3))
        self.box_predictors = nn.ModuleList(nn.Conv2d(channels, 4 * reg_max, 1) for _ in range(3))
        self.class_predictors = nn.ModuleList(nn.Conv2d(channels, num_classes, 1) for _ in range(3))

    def forward(self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        outputs = []
        for stem, box_predictor, class_predictor, feature in zip(
            self.stems, self.box_predictors, self.class_predictors, features
        ):
            hidden = stem(feature)
            outputs.append(torch.cat((box_predictor(hidden), class_predictor(hidden)), dim=1))
        return tuple(outputs)


class FSOCOTrainingHead(nn.Module):
    """One-class direct-distance head used with the DFL-free YOLO26-style loss."""

    def __init__(self, channels: int, num_classes: int = 1, reg_max: int = 1,
                 conv_style: str = "standard") -> None:
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        # YOLO26 uses reg_max=1: four direct l/t/r/b distances and class logits.
        self.output_channels = 4 + num_classes
        self.stems = nn.ModuleList(make_conv(channels, channels, style=conv_style) for _ in range(3))
        self.box_predictors = nn.ModuleList(nn.Conv2d(channels, 4, 1) for _ in range(3))
        self.class_predictors = nn.ModuleList(
            nn.Conv2d(channels, num_classes, 1) for _ in range(3)
        )
        # Sparse-object prior, following the usual YOLO detector bias setup.
        for stride, predictor in zip((4, 8, 16), self.class_predictors):
            prior = math.log(5.0 / num_classes / (640 / stride) ** 2)
            nn.init.constant_(predictor.bias, prior)
        for predictor in self.box_predictors:
            nn.init.constant_(predictor.bias, 1.0)

    def forward(self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        outputs = []
        for stem, box_predictor, class_predictor, feature in zip(
            self.stems, self.box_predictors, self.class_predictors, features
        ):
            hidden = stem(feature)
            outputs.append(torch.cat((box_predictor(hidden), class_predictor(hidden)), dim=1))
        return tuple(outputs)
