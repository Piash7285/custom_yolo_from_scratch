"""Run a minimal model forward pass after installing PyTorch."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import NanoDetector


def main() -> None:
    model = NanoDetector(num_classes=80).eval()
    images = torch.zeros(1, 3, 640, 640)
    with torch.inference_mode():
        predictions = model(images)

    shapes = [tuple(prediction.shape) for prediction in predictions]
    expected = [(1, 144, 80, 80), (1, 144, 40, 40), (1, 144, 20, 20)]
    if shapes != expected:
        raise RuntimeError(f"unexpected output shapes: {shapes}")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Forward pass succeeded. Parameters: {parameters:,}")
    print(f"Output shapes: {shapes}")


if __name__ == "__main__":
    main()
