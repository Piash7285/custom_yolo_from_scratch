"""Run the trained FSOCO cone detector on one image or a folder of images."""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image, ImageDraw

from models import FSOCOConeDetector
from models.fsoco_loss import (
    LOSS_VERSION,
    REG_MAX,
    STRIDES,
    decode_box_distances,
    flatten_predictions,
    make_anchors,
)


# Edit these settings, then run: python scripts/predict_fsoco.py
MODEL_PATH = PROJECT_ROOT / "checkpoints" / "best.pt"
MODE = "folder"  # "file" or "folder"
IMAGE_PATH = PROJECT_ROOT / "path" / "to" / "image.jpg"
FOLDER_PATH = PROJECT_ROOT / "camera_frames"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions1"

MAX_PIXELS = None  # None uses the pixel budget saved in the checkpoint.
CONFIDENCE_THRESHOLD = 0.10
NMS_IOU_THRESHOLD = 0.50
MAX_DETECTIONS = 50
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint.get("loss_version") != LOSS_VERSION:
        raise RuntimeError(
            "This checkpoint uses the previous five-value head. Train with the updated "
            "YOLO-style head first, then point MODEL_PATH to its best.pt or last_epoch.pt."
        )
    settings = checkpoint.get("settings", {})
    reg_max = settings.get("reg_max", REG_MAX)
    stem_weight = checkpoint["model_state_dict"].get("backbone.stem.conv.weight")
    input_channels = int(settings.get(
        "input_channels", stem_weight.shape[1] if stem_weight is not None else 3
    ))
    conv_style = settings.get("conv_style", "standard")
    model = FSOCOConeDetector(
        width_multiplier=settings.get("model_width", 0.5),
        depth=settings.get("model_depth", 1),
        neck_channels=settings.get("neck_channels", 64),
        reg_max=reg_max,
        input_channels=input_channels,
        conv_style=conv_style,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    print(f"Loaded {MODEL_PATH} on {device} ({'grayscale' if input_channels == 1 else 'RGB'}, "
          f"{conv_style} convolutions)")
    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    max_pixels = MAX_PIXELS or settings.get("max_pixels", 262_144)
    return model, device, max_pixels, input_channels


def prepare_image(image: Image.Image, max_pixels: int, input_channels: int = 3):
    original_width, original_height = image.size
    scale = min(1.0, math.sqrt(max_pixels / (original_width * original_height)))
    resized_width = max(1, round(original_width * scale))
    resized_height = max(1, round(original_height * scale))
    input_width = math.ceil(resized_width / 32) * 32
    input_height = math.ceil(resized_height / 32) * 32

    mode = "L" if input_channels == 1 else "RGB"
    resized = image.convert(mode).resize(
        (resized_width, resized_height), Image.Resampling.BILINEAR
    )
    fill = 114 if input_channels == 1 else (114, 114, 114)
    canvas = Image.new(mode, (input_width, input_height), fill)
    canvas.paste(resized, (0, 0))
    tensor = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
    if input_channels == 1:
        tensor = tensor.view(input_height, input_width).unsqueeze(0).float().div_(255.0)
    else:
        tensor = tensor.view(input_height, input_width, 3).permute(2, 0, 1).float().div_(255.0)
    return tensor.unsqueeze(0), scale


def box_iou(box_a, box_b) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return intersection / max(area_a + area_b - intersection, 1e-6)


def decode_predictions(outputs, scale: float):
    box_distances, class_logits = flatten_predictions(outputs)
    anchors, stride_tensor = make_anchors(outputs, STRIDES)
    boxes = decode_box_distances(box_distances, anchors, stride_tensor)[0]
    scores = class_logits[0].float().sigmoid()
    scores, indexes = scores.topk(min(300, scores.numel()))
    keep = scores >= CONFIDENCE_THRESHOLD
    candidates = [
        (score, [coordinate / scale for coordinate in box])
        for score, box in zip(scores[keep].cpu().tolist(), boxes[indexes[keep]].cpu().tolist())
    ]

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []
    while candidates and len(selected) < MAX_DETECTIONS:
        best = candidates.pop(0)
        selected.append(best)
        candidates = [
            candidate for candidate in candidates
            if box_iou(best[1], candidate[1]) < NMS_IOU_THRESHOLD
        ]
    return selected


def predict_image(model, device, image_path: Path, max_pixels: int, input_channels: int):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    tensor, scale = prepare_image(image, max_pixels, input_channels)
    with torch.inference_mode():
        outputs = model(tensor.to(device))
    detections = decode_predictions(outputs, scale)

    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 400))
    for score, (x1, y1, x2, y2) in detections:
        x1 = min(max(x1, 0), image.width)
        x2 = min(max(x2, 0), image.width)
        y1 = min(max(y1, 0), image.height)
        y2 = min(max(y2, 0), image.height)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=line_width)
        draw.text((x1, max(0, y1 - 14)), f"cone {score:.2f}", fill=(255, 40, 40))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{image_path.stem}_predictions.jpg"
    image.save(output_path, quality=92)
    print(f"{image_path.name}: {len(detections)} detections -> {output_path}")


def main():
    model, device, max_pixels, input_channels = load_model()
    if MODE == "file":
        if not IMAGE_PATH.is_file():
            raise FileNotFoundError(f"Image file not found: {IMAGE_PATH}")
        image_paths = [IMAGE_PATH]
    elif MODE == "folder":
        if not FOLDER_PATH.is_dir():
            raise FileNotFoundError(f"Image folder not found: {FOLDER_PATH}")
        image_paths = sorted(
            path for path in FOLDER_PATH.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise FileNotFoundError(f"No supported images found directly inside {FOLDER_PATH}")
    else:
        raise ValueError('MODE must be either "file" or "folder"')

    for image_path in image_paths:
        predict_image(model, device, image_path, max_pixels, input_channels)


if __name__ == "__main__":
    main()
