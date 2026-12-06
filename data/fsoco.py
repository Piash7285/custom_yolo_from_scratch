"""Reader and aspect-preserving transforms for FSOCO bounding-box exports."""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

FSOCO_CLASSES = ("blue_cone", "yellow_cone", "orange_cone", "large_orange_cone", "unknown_cone")
_FRAME_NUMBER = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class FSOCORecord:
    image_path: Path
    annotation_path: Path
    team: str
    sequence: str
    frame_number: int
    sequence_position: int
    sequence_chunk: int
    width: int
    height: int
    boxes: tuple[tuple[float, float, float, float], ...]
    original_classes: tuple[str, ...]

    @property
    def bucket_shape(self) -> tuple[int, int]:
        return target_shape(self.width, self.height)


def target_shape(width: int, height: int, max_pixels: int = 1_000_000, stride: int = 32) -> tuple[int, int]:
    """Proportionally resize under an area budget, then pad dimensions to stride."""
    if min(width, height, max_pixels, stride) < 1:
        raise ValueError("width, height, max_pixels, and stride must be positive")
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
    return math.ceil(resized_height / stride) * stride, math.ceil(resized_width / stride) * stride


def _filename_parts(image_path: Path) -> tuple[str, int]:
    match = _FRAME_NUMBER.search(image_path.stem)
    if match is None:
        raise ValueError(f"Image filename has no numeric frame suffix: {image_path.name}")
    sequence = image_path.stem[:match.start()].rstrip("_-") or image_path.parent.parent.name
    return sequence, int(match.group(1))


def _read_annotation(path: Path, image_path: Path):
    try:
        annotation: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        width, height = int(annotation["size"]["width"]), int(annotation["size"]["height"])
        objects = annotation.get("objects", [])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid FSOCO annotation {path}: {exc}") from exc
    boxes, classes = [], []
    for object_index, obj in enumerate(objects):
        class_name = obj.get("classTitle")
        if class_name not in FSOCO_CLASSES:
            raise ValueError(f"Unknown FSOCO class {class_name!r} in {path}")
        try:
            (x1, y1), (x2, y2) = obj["points"]["exterior"]
            box = (float(min(x1, x2)), float(min(y1, y2)), float(max(x1, x2)), float(max(y1, y2)))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid rectangle {object_index} in {path}") from exc
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError(f"Out-of-image box {box} in {path} ({width}x{height})")
        boxes.append(box)
        classes.append(class_name)
    return width, height, tuple(boxes), tuple(classes)


class FSOCOData:
    """Index team folders and annotate each frame with sequence/chunk metadata."""

    def __init__(self, root: str | Path, *, chunk_size: int = 10, lazy_annotations: bool = False,
                 max_images_per_team: int | None = None, seed: int = 42, progress: bool = False):
        self.root = Path(root).expanduser().resolve()
        self.lazy_annotations = lazy_annotations
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if max_images_per_team is not None and max_images_per_team < 1:
            raise ValueError("max_images_per_team must be positive or None")
        if not self.root.is_dir():
            raise FileNotFoundError(f"FSOCO dataset directory not found: {self.root}")
        pending = []
        team_dirs = sorted(path for path in self.root.iterdir() if path.is_dir())
        team_iterator = tqdm(team_dirs, desc="Indexing FSOCO teams", unit="team", disable=not progress,
                             file=sys.stdout, dynamic_ncols=True)
        for team_number, team_dir in enumerate(team_iterator):
            team_iterator.set_postfix_str(team_dir.name)
            image_dir, ann_dir = team_dir / "img", team_dir / "ann"
            if not image_dir.is_dir() or not ann_dir.is_dir():
                continue
            image_paths = sorted(path for path in image_dir.iterdir() if path.is_file())
            if max_images_per_team is not None and len(image_paths) > max_images_per_team:
                rng = random.Random(seed + team_number)
                image_paths = sorted(rng.sample(image_paths, max_images_per_team))
            for image_path in image_paths:
                annotation_path = ann_dir / f"{image_path.name}.json"
                if not annotation_path.is_file():
                    raise FileNotFoundError(f"Missing annotation for {image_path}; expected {annotation_path}")
                sequence, number = _filename_parts(image_path)
                if lazy_annotations:
                    try:
                        with Image.open(image_path) as image:
                            width, height = image.size
                    except OSError as exc:
                        raise ValueError(f"Could not read image dimensions for {image_path}: {exc}") from exc
                    boxes, classes = (), ()
                else:
                    width, height, boxes, classes = _read_annotation(annotation_path, image_path)
                pending.append((image_path, annotation_path, team_dir.name, sequence, number, width, height, boxes, classes))
        if not pending:
            raise ValueError(f"No team image/annotation pairs found under {self.root}")
        groups: dict[tuple[str, str], list[int]] = {}
        for index, row in enumerate(pending):
            groups.setdefault((row[2], row[3]), []).append(index)
        positions = {}
        for indexes in groups.values():
            indexes.sort(key=lambda index: pending[index][4])
            positions.update({index: (pos, pos // chunk_size) for pos, index in enumerate(indexes)})
        self.records = tuple(
            FSOCORecord(row[0], row[1], row[2], row[3], row[4], *positions[i], row[5], row[6], row[7], row[8])
            for i, row in enumerate(pending)
        )

    @property
    def teams(self) -> tuple[str, ...]:
        return tuple(sorted({record.team for record in self.records}))

    def team_counts(self) -> dict[str, dict[str, int]]:
        counts = {team: Counter() for team in self.teams}
        for record in self.records:
            classes = record.original_classes
            if self.lazy_annotations:
                _, _, _, classes = _read_annotation(record.annotation_path, record.image_path)
            counts[record.team].update(classes)
        return {team: dict(counts[team]) for team in self.teams}

    def split_by_team(self, validation_teams: set[str], test_teams: set[str]) -> dict[str, tuple[int, ...]]:
        if validation_teams & test_teams:
            raise ValueError("validation and test teams must be disjoint")
        unknown = (validation_teams | test_teams) - set(self.teams)
        if unknown:
            raise ValueError(f"Unknown teams in split: {sorted(unknown)}")
        split = {"train": [], "validation": [], "test": []}
        for index, record in enumerate(self.records):
            target = "validation" if record.team in validation_teams else "test" if record.team in test_teams else "train"
            split[target].append(index)
        return {name: tuple(indices) for name, indices in split.items()}


class FSOCOTrainDataset(Dataset[dict[str, Any]]):
    """Images, transformed boxes, one-class labels, and retained source labels."""

    def __init__(self, data: FSOCOData, record_indices=None, *, max_pixels: int = 1_000_000,
                 stride: int = 32, input_channels: int = 3):
        self.data = data
        self.indices = tuple(range(len(data.records))) if record_indices is None else tuple(record_indices)
        self.max_pixels, self.stride = max_pixels, stride
        if input_channels not in (1, 3):
            raise ValueError("input_channels must be 1 (grayscale) or 3 (RGB)")
        self.input_channels = input_channels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        record_index = self.indices[item]
        record = self.data.records[record_index]
        boxes_data, original_classes = record.boxes, record.original_classes
        if self.data.lazy_annotations:
            ann_width, ann_height, boxes_data, original_classes = _read_annotation(
                record.annotation_path, record.image_path
            )
            if (ann_width, ann_height) != (record.width, record.height):
                raise ValueError(f"Image/annotation dimensions differ for {record.image_path}")
        out_h, out_w = target_shape(record.width, record.height, self.max_pixels, self.stride)
        scale = min(1.0, math.sqrt(self.max_pixels / (record.width * record.height)))
        resized_w, resized_h = max(1, round(record.width * scale)), max(1, round(record.height * scale))
        with Image.open(record.image_path) as image:
            if image.size != (record.width, record.height):
                raise ValueError(
                    f"Image/annotation dimensions differ for {record.image_path}: "
                    f"{image.size} vs {(record.width, record.height)}"
                )
            mode = "L" if self.input_channels == 1 else "RGB"
            image = image.convert(mode).resize((resized_w, resized_h), Image.Resampling.BILINEAR)
            fill = 114 if self.input_channels == 1 else (114, 114, 114)
            canvas = Image.new(mode, (out_w, out_h), fill)
            canvas.paste(image, (0, 0))
            pixels = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
            if self.input_channels == 1:
                pixels = pixels.view(out_h, out_w).unsqueeze(0).float().div_(255.0)
            else:
                pixels = pixels.view(out_h, out_w, 3).permute(2, 0, 1).float().div_(255.0)
        boxes = torch.tensor(boxes_data, dtype=torch.float32).reshape(-1, 4)
        if boxes.numel():
            boxes *= scale
        return {
            "image": pixels,
            "image_path": record.image_path,
            "boxes": boxes,
            "labels": torch.zeros((len(boxes_data),), dtype=torch.long),
            "original_classes": original_classes,
            "record_index": record_index,
            "team": record.team,
            "sequence": record.sequence,
            "frame_number": record.frame_number,
            "sequence_position": record.sequence_position,
            "sequence_chunk": record.sequence_chunk,
            "scale": scale,
            "original_size": (record.height, record.width),
        }


def collate_fsoco(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    shapes = {tuple(sample["image"].shape[-2:]) for sample in samples}
    if len(shapes) != 1:
        raise ValueError(f"batch contains different image shapes: {sorted(shapes)}; use FSOCOBatchSampler")
    return {
        "images": torch.stack([sample["image"] for sample in samples]),
        "boxes": [sample["boxes"] for sample in samples],
        "labels": [sample["labels"] for sample in samples],
        "original_classes": [sample["original_classes"] for sample in samples],
        "record_indices": [sample["record_index"] for sample in samples],
        "teams": [sample["team"] for sample in samples],
        "sequences": [sample["sequence"] for sample in samples],
        "frame_numbers": [sample["frame_number"] for sample in samples],
        "sequence_chunks": [sample["sequence_chunk"] for sample in samples],
        "scales": [sample["scale"] for sample in samples],
        "original_sizes": [sample["original_size"] for sample in samples],
    }
