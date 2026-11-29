"""Inspect the FSOCO data and save a summary JSON report."""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


NUMBER_AT_END = re.compile(r"(\d+)$")

# Change these values, then run this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "fsoco_bounding_boxes_train"
OUTPUT_FILE = PROJECT_ROOT / "fsoco_analysis.json"
APPEARANCE_WINDOWS = 2
FRAMES_PER_WINDOW = 12


@dataclass
class Frame:
    image_path: Path
    annotation_path: Path
    frame_number: int


def frame_number(path: Path) -> int:
    match = NUMBER_AT_END.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot extract a final frame number from {path.name}")
    return int(match.group(1))


def thumbnail(path: Path) -> list[int]:
    """Return a compact grayscale image used only to compare frame appearance."""
    with Image.open(path) as image:
        image = image.convert("L").resize((48, 27), Image.Resampling.BILINEAR)
        return list(image.get_flattened_data())


def mean_absolute_difference(a: list[int], b: list[int]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / (len(a) * 255)


def percentile(values: list[float], percentage: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentage / 100)
    return ordered[index]


def main() -> None:
    root = DATASET_ROOT.resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset folder does not exist: {root}")

    class_counts: Counter[str] = Counter()
    dimensions: Counter[tuple[int, int]] = Counter()
    objects_per_image: list[int] = []
    box_area_fractions: list[float] = []
    box_heights: list[int] = []
    box_heights_by_dimension: dict[tuple[int, int], list[int]] = {}
    team_rows: list[dict[str, object]] = []
    adjacent_differences: list[float] = []
    ten_step_differences: list[float] = []
    random_differences: list[float] = []

    for team_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        image_dir = team_dir / "img"
        annotation_dir = team_dir / "ann"
        frames = [
            Frame(image, annotation_dir / f"{image.name}.json", frame_number(image))
            for image in image_dir.iterdir()
            if image.is_file()
        ]
        frames.sort(key=lambda frame: frame.frame_number)
        if not frames:
            continue

        team_objects = 0
        team_class_counts: Counter[str] = Counter()
        team_dimensions: Counter[tuple[int, int]] = Counter()
        missing_annotations = 0
        for frame in frames:
            if not frame.annotation_path.is_file():
                missing_annotations += 1
                continue
            annotation = json.loads(frame.annotation_path.read_text(encoding="utf-8"))
            width = annotation["size"]["width"]
            height = annotation["size"]["height"]
            dimensions[(width, height)] += 1
            team_dimensions[(width, height)] += 1
            objects = annotation.get("objects", [])
            objects_per_image.append(len(objects))
            team_objects += len(objects)
            for object_annotation in objects:
                class_counts[object_annotation["classTitle"]] += 1
                team_class_counts[object_annotation["classTitle"]] += 1
                (x1, y1), (x2, y2) = object_annotation["points"]["exterior"]
                box_width = abs(x2 - x1)
                box_height = abs(y2 - y1)
                box_heights.append(box_height)
                box_heights_by_dimension.setdefault((width, height), []).append(box_height)
                box_area_fractions.append((box_width * box_height) / (width * height))

        window_length = min(FRAMES_PER_WINDOW, len(frames))
        window_starts = (
            [
                round((len(frames) - window_length) * (window_index + 1) / (APPEARANCE_WINDOWS + 1))
                for window_index in range(APPEARANCE_WINDOWS)
            ]
            if APPEARANCE_WINDOWS
            else []
        )
        appearance_windows = [
            [thumbnail(frame.image_path) for frame in frames[start : start + window_length]]
            for start in sorted(set(window_starts))
        ]
        thumbs = [thumb for window in appearance_windows for thumb in window]
        adjacent = [
            mean_absolute_difference(window[i], window[i + 1])
            for window in appearance_windows
            for i in range(len(window) - 1)
        ]
        ten_step = [
            mean_absolute_difference(window[i], window[i + 10])
            for window in appearance_windows
            for i in range(len(window) - 10)
        ]
        rng = random.Random(team_dir.name)
        random_pairs = [rng.sample(range(len(thumbs)), 2) for _ in range(min(64, len(thumbs) // 2))]
        random_pairs = [(left, right) for left, right in random_pairs if left != right]
        random_frame = [mean_absolute_difference(thumbs[left], thumbs[right]) for left, right in random_pairs]
        adjacent_differences.extend(adjacent)
        ten_step_differences.extend(ten_step)
        random_differences.extend(random_frame)

        gaps = [frames[i + 1].frame_number - frames[i].frame_number for i in range(len(frames) - 1)]
        team_rows.append(
            {
                "team": team_dir.name,
                "images": len(frames),
                "objects": team_objects,
                "objects_per_image": round(team_objects / len(frames), 2),
                "classes": dict(team_class_counts),
                "dimensions": len(team_dimensions),
                "most_common_dimension": team_dimensions.most_common(1)[0][0],
                "median_filename_gap": statistics.median(gaps) if gaps else 0,
                "adjacent_frame_difference": round(statistics.median(adjacent), 4) if adjacent else None,
                "ten_step_difference": round(statistics.median(ten_step), 4) if ten_step else None,
                "random_within_team_difference": round(statistics.median(random_frame), 4) if random_frame else None,
                "missing_annotations": missing_annotations,
            }
        )

    report = {
        "images": sum(row["images"] for row in team_rows),
        "team_count": len(team_rows),
        "classes": dict(class_counts.most_common()),
        "objects": sum(class_counts.values()),
        "empty_images": sum(count == 0 for count in objects_per_image),
        "unique_dimensions": len(dimensions),
        "most_common_dimensions": [
            {"width": width, "height": height, "images": count}
            for (width, height), count in dimensions.most_common(12)
        ],
        "objects_per_image": {
            "median": statistics.median(objects_per_image),
            "p90": percentile(objects_per_image, 90),
            "maximum": max(objects_per_image),
        },
        "box_height_pixels": {
            "median": statistics.median(box_heights),
            "p10": percentile(box_heights, 10),
            "p90": percentile(box_heights, 90),
        },
        "box_area_fraction": {
            "median": round(statistics.median(box_area_fractions), 7),
            "p90": round(percentile(box_area_fractions, 90), 7),
            "under_0_1_percent": sum(value < 0.001 for value in box_area_fractions),
        },
        "common_dimension_box_height_pixels": [
            {
                "width": width,
                "height": height,
                "images": image_count,
                "p10": percentile(box_heights_by_dimension[(width, height)], 10),
                "median": statistics.median(box_heights_by_dimension[(width, height)]),
                "p90": percentile(box_heights_by_dimension[(width, height)], 90),
            }
            for (width, height), image_count in dimensions.most_common(12)
        ],
        "appearance_difference": {
            "definition": "mean absolute grayscale thumbnail difference; lower means more visually similar",
            "adjacent_median": round(statistics.median(adjacent_differences), 4) if adjacent_differences else None,
            "ten_positions_apart_median": round(statistics.median(ten_step_differences), 4) if ten_step_differences else None,
            "random_within_team_median": round(statistics.median(random_differences), 4) if random_differences else None,
        },
        "teams": team_rows,
    }
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Analysis saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
