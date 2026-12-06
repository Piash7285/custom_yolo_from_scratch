"""Turn the images in one folder into an MP4 video."""

from __future__ import annotations

import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


# Edit these values, then run: python scripts/images_to_video.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_FOLDER = PROJECT_ROOT / "outputs/predictions1"
OUTPUT_VIDEO = PROJECT_ROOT / "outputs" / "predictions1.mp4"
FPS = 30
BACKGROUND = (0, 0, 0)  # Padding color for mixed image sizes.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_sort_key(path: Path):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", path.name)
    )


def main():
    if not IMAGE_FOLDER.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_FOLDER}")

    images = sorted(
        (path for path in IMAGE_FOLDER.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_sort_key,
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {IMAGE_FOLDER}")

    # MP4/H.264 works best with even dimensions; round up to multiples of 16.
    with Image.open(images[0]) as first:
        max_width, max_height = first.width, first.height
    for path in images[1:]:
        with Image.open(path) as image:
            max_width = max(max_width, image.width)
            max_height = max(max_height, image.height)
    video_width = ((max_width + 15) // 16) * 16
    video_height = ((max_height + 15) // 16) * 16

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        OUTPUT_VIDEO,
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    ) as writer:
        for index, path in enumerate(images, start=1):
            with Image.open(path) as source:
                image = source.convert("RGB")
            scale = min(video_width / image.width, video_height / image.height, 1.0)
            resized_size = (round(image.width * scale), round(image.height * scale))
            if resized_size != image.size:
                image = image.resize(resized_size, Image.Resampling.LANCZOS)

            frame = Image.new("RGB", (video_width, video_height), BACKGROUND)
            x = (video_width - image.width) // 2
            y = (video_height - image.height) // 2
            frame.paste(image, (x, y))
            writer.append_data(np.asarray(frame))
            print(f"Added {index}/{len(images)}: {path.name}")

    print(f"Saved {len(images)} frames to {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
