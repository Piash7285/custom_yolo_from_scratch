"""YOLO26-style task-aligned, CIoU, BCE, and DFL-free box loss for FSOCO cones."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


STRIDES = (4, 8, 16)
REG_MAX = 1
LOSS_VERSION = "yolo26style_l1_taskaligned_stal_v1"
TASK_ALIGNED_TOPK = 8
TASK_ALIGNED_ALPHA = 0.5
TASK_ALIGNED_BETA = 6.0
BOX_GAIN = 7.5
CLASS_GAIN = 0.5
DISTANCE_GAIN = 1.5


def flatten_predictions(outputs):
    """Return direct l/t/r/b distances [B,N,4] and one-class logits [B,N]."""
    flat = torch.cat(
        [output.permute(0, 2, 3, 1).reshape(output.shape[0], -1, output.shape[1]) for output in outputs],
        dim=1,
    )
    return flat[..., :4], flat[..., 4]


def make_anchors(outputs, strides=STRIDES):
    """Create pixel-space cell centers and a stride value for each prediction."""
    points, all_strides = [], []
    device = outputs[0].device
    for output, stride in zip(outputs, strides):
        height, width = output.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        points.append(torch.stack((x, y), dim=-1).reshape(-1, 2) * stride)
        all_strides.append(torch.full((height * width,), stride, device=device, dtype=torch.float32))
    return torch.cat(points), torch.cat(all_strides)


def decode_box_distances(pred_distances, anchor_points, stride_tensor):
    """Decode direct l/t/r/b values to pixel-space xyxy boxes."""
    distances = pred_distances.float() * stride_tensor[None, :, None]
    left_top = anchor_points[None] - distances[..., :2]
    right_bottom = anchor_points[None] + distances[..., 2:]
    return torch.cat((left_top, right_bottom), dim=-1)


def _pairwise_iou(boxes_a, boxes_b):
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).clamp(min=0).prod(dim=-1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).clamp(min=0).prod(dim=-1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection + 1e-7)


def _ciou(boxes_a, boxes_b):
    """Complete IoU for aligned xyxy box tensors."""
    top_left = torch.maximum(boxes_a[:, :2], boxes_b[:, :2])
    bottom_right = torch.minimum(boxes_a[:, 2:], boxes_b[:, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)
    size_a = (boxes_a[:, 2:] - boxes_a[:, :2]).clamp(min=1e-6)
    size_b = (boxes_b[:, 2:] - boxes_b[:, :2]).clamp(min=1e-6)
    area_a, area_b = size_a.prod(dim=-1), size_b.prod(dim=-1)
    iou = intersection / (area_a + area_b - intersection + 1e-7)
    center_a = (boxes_a[:, :2] + boxes_a[:, 2:]) * 0.5
    center_b = (boxes_b[:, :2] + boxes_b[:, 2:]) * 0.5
    center_distance = (center_a - center_b).square().sum(dim=-1)
    enclosing_min = torch.minimum(boxes_a[:, :2], boxes_b[:, :2])
    enclosing_max = torch.maximum(boxes_a[:, 2:], boxes_b[:, 2:])
    diagonal = (enclosing_max - enclosing_min).square().sum(dim=-1) + 1e-7
    aspect = (4 / math.pi**2) * (
        torch.atan(size_b[:, 0] / size_b[:, 1]) - torch.atan(size_a[:, 0] / size_a[:, 1])
    ).square()
    alpha = aspect / (1 - iou + aspect + 1e-7)
    return iou - center_distance / diagonal - alpha * aspect


def _assign_targets(pred_boxes, pred_scores, anchor_points, boxes_per_image):
    """Task-aligned top-k matching, with IoU-based conflict resolution."""
    batch_size, anchor_count = pred_scores.shape
    device = pred_scores.device
    target_boxes = torch.zeros((batch_size, anchor_count, 4), device=device, dtype=torch.float32)
    target_scores = torch.zeros((batch_size, anchor_count), device=device, dtype=torch.float32)
    foreground = torch.zeros((batch_size, anchor_count), device=device, dtype=torch.bool)

    for batch_index, image_boxes in enumerate(boxes_per_image):
        gt_boxes = image_boxes.to(device=device, dtype=torch.float32).reshape(-1, 4)
        if gt_boxes.numel() == 0:
            continue

        overlaps = _pairwise_iou(pred_boxes[batch_index].detach(), gt_boxes).clamp(min=0)
        # STAL: for assignment only, expand each side smaller than stride 8
        # around its center. Regression and IoU targets remain the original box.
        candidate_boxes = gt_boxes.clone()
        center = (candidate_boxes[:, :2] + candidate_boxes[:, 2:]) * 0.5
        size = candidate_boxes[:, 2:] - candidate_boxes[:, :2]
        size = torch.maximum(size, size.new_full(size.shape, STRIDES[1]))
        candidate_boxes[:, :2] = center - size * 0.5
        candidate_boxes[:, 2:] = center + size * 0.5
        inside = (
            (anchor_points[:, None, 0] > candidate_boxes[None, :, 0])
            & (anchor_points[:, None, 1] > candidate_boxes[None, :, 1])
            & (anchor_points[:, None, 0] < candidate_boxes[None, :, 2])
            & (anchor_points[:, None, 1] < candidate_boxes[None, :, 3])
        )
        alignment = pred_scores[batch_index].detach().sigmoid().clamp(min=1e-9)[:, None].pow(TASK_ALIGNED_ALPHA)
        alignment = alignment * overlaps.pow(TASK_ALIGNED_BETA) * inside

        topk = min(TASK_ALIGNED_TOPK, anchor_count)
        top_values, top_indices = alignment.topk(topk, dim=0)
        matches = torch.zeros_like(alignment, dtype=torch.bool)
        matches.scatter_(0, top_indices, top_values > 0)

        # A location selected by multiple boxes goes to the box with the best IoU.
        multi_match = matches.sum(dim=1) > 1
        if multi_match.any():
            rows = multi_match.nonzero(as_tuple=True)[0]
            best_gt = overlaps[rows].masked_fill(~matches[rows], -1).argmax(dim=1)
            matches[rows] = F.one_hot(best_gt, num_classes=gt_boxes.shape[0]).bool()

        is_foreground = matches.any(dim=1)
        if not is_foreground.any():
            continue
        matched_gt = matches[is_foreground].to(torch.int64).argmax(dim=1)
        foreground[batch_index] = is_foreground
        target_boxes[batch_index, is_foreground] = gt_boxes[matched_gt]

        fg_rows = is_foreground.nonzero(as_tuple=True)[0]
        for gt_index in range(gt_boxes.shape[0]):
            gt_rows = fg_rows[matched_gt == gt_index]
            if gt_rows.numel() == 0:
                continue
            max_alignment = alignment[:, gt_index].max().clamp(min=1e-9)
            max_iou = overlaps[gt_rows, gt_index].max()
            target_scores[batch_index, gt_rows] = (
                alignment[gt_rows, gt_index] * max_iou / max_alignment
            ).clamp_(0, 1)

    return target_boxes, target_scores, foreground


def fsoco_detection_loss(outputs, boxes_per_image, image_height: int | None = None, image_width: int | None = None):
    """YOLO26-style loss; returns total, cls, CIoU, normalized L1, and positive count."""
    if image_height is None or image_width is None:
        raise ValueError("image_height and image_width are needed to normalize L1 box distances")
    box_distances, class_logits = flatten_predictions(outputs)
    anchor_points, stride_tensor = make_anchors(outputs)
    pred_boxes = decode_box_distances(box_distances, anchor_points, stride_tensor)

    with torch.no_grad():
        target_boxes, target_scores, foreground = _assign_targets(
            pred_boxes, class_logits, anchor_points, boxes_per_image
        )

    normalizer = target_scores.sum().clamp(min=1.0)
    cls_loss = F.binary_cross_entropy_with_logits(
        class_logits.float(), target_scores, reduction="sum"
    ) / normalizer

    box_loss = class_logits.new_zeros((), dtype=torch.float32)
    distance_loss = class_logits.new_zeros((), dtype=torch.float32)
    positive_count = int(foreground.sum().item())
    if positive_count:
        weights = target_scores[foreground]
        box_loss = ((1.0 - _ciou(pred_boxes[foreground], target_boxes[foreground])) * weights).sum() / normalizer

        target_ltrb_pixels = torch.stack(
            (
                anchor_points[None, :, 0] - target_boxes[..., 0],
                anchor_points[None, :, 1] - target_boxes[..., 1],
                target_boxes[..., 2] - anchor_points[None, :, 0],
                target_boxes[..., 3] - anchor_points[None, :, 1],
            ),
            dim=-1,
        )[foreground]
        scale = target_ltrb_pixels.new_tensor((image_width, image_height, image_width, image_height))
        target_ltrb = target_ltrb_pixels / scale
        pred_ltrb = box_distances[foreground].float() * stride_tensor[None, :, None].expand(
            box_distances.shape[0], -1, 4
        )[foreground]
        pred_ltrb = pred_ltrb / scale
        per_anchor_l1 = F.l1_loss(pred_ltrb, target_ltrb, reduction="none").mean(dim=-1)
        distance_loss = (per_anchor_l1 * weights).sum() / normalizer

    total_loss = BOX_GAIN * box_loss + CLASS_GAIN * cls_loss + DISTANCE_GAIN * distance_loss
    return total_loss, cls_loss.detach(), box_loss.detach(), distance_loss.detach(), positive_count
