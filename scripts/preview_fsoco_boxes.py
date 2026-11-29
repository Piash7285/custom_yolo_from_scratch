"""Render FSOCO annotations before and after the model-input transform."""

from __future__ import annotations

import random
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.fsoco import FSOCO_CLASSES, FSOCOData, FSOCOTrainDataset


COLORS = {
    "blue_cone": (40, 120, 255),
    "yellow_cone": (255, 220, 0),
    "orange_cone": (255, 105, 0),
    "large_orange_cone": (255, 45, 45),
    "unknown_cone": (230, 70, 220),
}

# Change these values, then run this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "fsoco_bounding_boxes_train"
OUTPUT_DIR = PROJECT_ROOT / "outputs/fsoco_box_preview"
SAMPLE_COUNT = 12
RANDOM_SEED = 13
MAX_PIXELS = 1_000_000
PREVIEW_WIDTH = 1200
CONTACT_SHEET_CELL_WIDTH = 1000
TEAMS = None  # Example: {"amz", "wfm"}; None selects across all teams.


def draw_boxes(image: Image.Image, boxes, labels) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 300))
    font = ImageFont.load_default()
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = (float(value) for value in box)
        color = COLORS.get(label, (0, 255, 0))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        text = f"cone / {label}"
        bounds = draw.textbbox((0, 0), text, font=font)
        text_height = bounds[3] - bounds[1]
        text_y = max(0, y1 - text_height - 4)
        draw.rectangle((x1, text_y, x1 + bounds[2] + 6, text_y + text_height + 4), fill=(0, 0, 0))
        draw.text((x1 + 3, text_y + 2), text, fill=color, font=font)
    return image


def fit_preview(image: Image.Image, max_width: int) -> Image.Image:
    scale = min(1.0, max_width / image.width)
    if scale == 1.0:
        return image
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS)


def make_pair(original: Image.Image, transformed: Image.Image, metadata: str, width: int) -> Image.Image:
    left = fit_preview(original, width)
    right = fit_preview(transformed, width)
    height = max(left.height, right.height)
    header = 48
    gap = 12
    pair = Image.new("RGB", (width * 2 + gap, height + header), (35, 35, 35))
    draw = ImageDraw.Draw(pair)
    font = ImageFont.load_default()
    draw.text((8, 8), f"Original {original.width}x{original.height}", fill="white", font=font)
    draw.text((width + gap + 8, 8), f"Model input {transformed.width}x{transformed.height}", fill="white", font=font)
    draw.text((8, 27), metadata, fill=(210, 210, 210), font=font)
    pair.paste(left, (0, header))
    pair.paste(right, (width + gap, header))
    return pair


def main() -> None:
    data = FSOCOData(DATASET_ROOT)
    eligible = [index for index, record in enumerate(data.records) if TEAMS is None or record.team in TEAMS]
    if not eligible:
        raise SystemExit("No images match the requested team selection")

    # Pick at most one frame from each team on each pass, spreading examples
    # across contributors before revisiting any one team's sequence.
    rng = random.Random(RANDOM_SEED)
    by_team = {}
    for index in eligible:
        by_team.setdefault(data.records[index].team, []).append(index)
    for indices in by_team.values():
        rng.shuffle(indices)
    selected = []
    while len(selected) < min(SAMPLE_COUNT, len(eligible)):
        teams = list(by_team)
        rng.shuffle(teams)
        for team in teams:
            if by_team[team] and len(selected) < min(SAMPLE_COUNT, len(eligible)):
                selected.append(by_team[team].pop())

    dataset = FSOCOTrainDataset(data, selected, max_pixels=MAX_PIXELS, stride=32)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for dataset_index, record_index in enumerate(selected):
        record = data.records[record_index]
        sample = dataset[dataset_index]
        with Image.open(record.image_path) as source:
            source = source.convert("RGB")
            original = draw_boxes(source, record.boxes, record.original_classes)
        transformed_tensor = sample["image"].mul(255).byte().permute(1, 2, 0).contiguous().numpy()
        transformed = Image.fromarray(transformed_tensor, mode="RGB")
        transformed = draw_boxes(transformed, sample["boxes"].tolist(), sample["original_classes"])
        metadata = f"team={record.team}  sequence={record.sequence}  frame={record.frame_number}  cones={len(record.boxes)}"
        comparison = make_pair(original, transformed, metadata, PREVIEW_WIDTH)
        filename = f"{len(comparisons) + 1:02d}_{record.team}_{record.sequence}_{record.frame_number:05d}.jpg"
        comparison.save(OUTPUT_DIR / filename, quality=92)
        comparisons.append((comparison, filename))

    # Compact contact sheets make it easy to scan all chosen teams at once.
    per_page = 4
    for page_index in range(0, len(comparisons), per_page):
        page_items = comparisons[page_index : page_index + per_page]
        thumbnails = [fit_preview(image, CONTACT_SHEET_CELL_WIDTH) for image, _ in page_items]
        cell_width = max(image.width for image in thumbnails)
        cell_height = max(image.height for image in thumbnails)
        sheet = Image.new("RGB", (cell_width * 2, cell_height * 2), (25, 25, 25))
        for slot, comparison in enumerate(thumbnails):
            x = (slot % 2) * cell_width
            y = (slot // 2) * cell_height
            sheet.paste(comparison, (x, y))
        sheet.save(OUTPUT_DIR / f"contact_sheet_{page_index // per_page + 1:02d}.jpg", quality=90)

    print(f"Rendered {len(comparisons)} samples from {len({data.records[i].team for i in selected})} teams to {OUTPUT_DIR}")
    print(f"Color legend: {', '.join(FSOCO_CLASSES)}")


if __name__ == "__main__":
    main()
