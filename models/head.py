"""Anchor-free detection head."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import ConvBNAct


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
    """Predict center offsets, box size, and cone confidence at three scales."""

    output_channels = 5

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.stems = nn.ModuleList(ConvBNAct(channels, channels) for _ in range(3))
        self.predictors = nn.ModuleList(nn.Conv2d(channels, self.output_channels, 1) for _ in range(3))
        for predictor in self.predictors:
            nn.init.constant_(predictor.bias[4], -4.5)

    def forward(self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        return tuple(predictor(stem(feature)) for stem, predictor, feature in zip(self.stems, self.predictors, features))
