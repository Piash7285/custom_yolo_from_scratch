"""Small anchor-free assignment and loss for the first FSOCO training run."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


STRIDES = (4, 8, 16)


def _scale_for_box(width: float, height: float) -> int:
    size = max(width, height)
    return 0 if size <= 32 else 1 if size <= 96 else 2


def _assign_targets(outputs, boxes_per_image, image_height: int, image_width: int):
    batch_size = outputs[0].shape[0]
    targets = [torch.zeros_like(output[:, 4]) for output in outputs]
    positive_locations: list[list[tuple[int, int, int, torch.Tensor]]] = [[] for _ in outputs]
    for batch_index, boxes in enumerate(boxes_per_image):
        boxes = boxes.to(device=outputs[0].device, dtype=torch.float32)
        occupied = [set() for _ in outputs]
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            scale_index = _scale_for_box(width, height)
            stride = STRIDES[scale_index]
            grid_h, grid_w = outputs[scale_index].shape[-2:]
            center_x, center_y = (x1 + x2) * 0.5 / stride, (y1 + y2) * 0.5 / stride
            base_x = min(max(int(center_x), 0), grid_w - 1)
            base_y = min(max(int(center_y), 0), grid_h - 1)

            # If two cones land in the same cell, use the nearest free neighbor.
            candidates = sorted(
                ((gx, gy) for gy in range(max(0, base_y - 3), min(grid_h, base_y + 4))
                 for gx in range(max(0, base_x - 3), min(grid_w, base_x + 4))),
                key=lambda pos: (pos[0] - center_x) ** 2 + (pos[1] - center_y) ** 2,
            )
            location = next((pos for pos in candidates if pos not in occupied[scale_index]), None)
            if location is None:
                continue
            gx, gy = location
            occupied[scale_index].add(location)
            regression_target = torch.tensor(
                [center_x - gx, center_y - gy, math.log(width / stride), math.log(height / stride)],
                device=outputs[0].device,
            )
            targets[scale_index][batch_index, gy, gx] = 1.0
            positive_locations[scale_index].append((batch_index, gy, gx, regression_target))
    return targets, positive_locations


def fsoco_detection_loss(outputs, boxes_per_image, image_height: int, image_width: int):
    """Return total loss and its confidence/box parts for logging."""
    targets, positives = _assign_targets(outputs, boxes_per_image, image_height, image_width)
    confidence_loss = outputs[0].new_zeros(())
    box_loss = outputs[0].new_zeros(())
    positive_count = 0
    for scale_index, (output, target, locations) in enumerate(zip(outputs, targets, positives)):
        logits = output[:, 4]
        probabilities = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = probabilities * target + (1.0 - probabilities) * (1.0 - target)
        alpha_t = 0.25 * target + 0.75 * (1.0 - target)
        confidence_loss = confidence_loss + (alpha_t * (1.0 - p_t).pow(2) * bce).mean()
        if locations:
            predictions, regression_targets = [], []
            for batch_index, gy, gx, regression_target in locations:
                predictions.append(output[batch_index, :4, gy, gx])
                regression_targets.append(regression_target)
            predictions = torch.stack(predictions)
            regression_targets = torch.stack(regression_targets)
            box_loss = box_loss + F.smooth_l1_loss(predictions, regression_targets, beta=1.0, reduction="mean")
            positive_count += len(locations)
    box_loss = box_loss / max(1, len(outputs))
    total_loss = confidence_loss + 5.0 * box_loss
    return total_loss, confidence_loss.detach(), box_loss.detach(), positive_count
