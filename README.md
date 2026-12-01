# YOLO-inspired detector from scratch

This is a standalone PyTorch implementation for learning and experimentation.
It contains no Ultralytics package, code, or pretrained weights.

The generic Nano model produces raw, anchor-free predictions at strides 8, 16,
and 32. A separate `FSOCOConeDetector` uses one cone class and strides 4, 8,
and 16 for FSOCO's smaller objects. Both use a convolutional backbone, a
feature-pyramid neck, and a decoupled detection head.

## Current layout

```text
configs/            Model settings that can later be copied to a cloud run
data/               FSOCO annotation reader, transforms, and batch sampler
models/             PyTorch architecture, written in this repository
scripts/            Runnable checks and later training commands
tests/              CPU/GPU unit tests for the model and data path
```

The generic Nano head emits `4 × reg_max` box-distribution logits followed by
one class logit per category (144 channels with the 80-class defaults). The
FSOCO head uses five values at each location: center x/y offsets, log
width/height, and cone confidence. Its training targets and loss live in
`models/fsoco_loss.py`.

The FSOCO model defaults are in `configs/model_fsoco.yaml` and match the
`FSOCOConeDetector` constructor. YAML files currently document settings; Python
does not load them automatically.

## FSOCO data path

`data/fsoco.py` reads the provided team folders and rectangle annotations. The
five source labels are retained on every sample, while the detector target is
the single class `cone`. Images are resized proportionally under a configurable
pixel-area limit and padded on the right and bottom to a multiple of the
network stride. Bounding boxes receive the same resize scale; padding does not
move them.

`data/sampler.py` groups images by the resulting tensor shape, interleaves
samples across team/sequence/ten-frame chunk queues, then reshuffles batches
each epoch. It yields every sample, including partial final batches. The fixed
whole-team split is in `configs/fsoco_split.json`; it assigns 29 teams to
training, 6 to validation, and 6 to testing.

To visually inspect labels before and after preprocessing, edit the values at
the top of `scripts/preview_fsoco_boxes.py`, then run:

```powershell
.venv\Scripts\python.exe scripts\preview_fsoco_boxes.py
```

The script writes side-by-side previews to `outputs/fsoco_box_preview/` by
default. Box colors show the retained original cone labels; the detector target
itself remains the single class `cone`.

Run the FSOCO data checks with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Local setup

The project environment currently has PyTorch with CUDA support. To check the
model forward pass, run:

```powershell
.venv\Scripts\python.exe scripts\smoke_test_model.py
```

Expected prediction shapes for a batch of one 640×640 image are:

```text
(1, 144, 80, 80)
(1, 144, 40, 40)
(1, 144, 20, 20)
```

## Train a proof of concept

Run this from the project folder:

```powershell
.venv\Scripts\python.exe scripts\train_fsoco.py
```

The script uses the whole-team split and the size-aware, sequence-interleaving
sampler; test teams stay untouched. Edit the settings at the top of
`scripts/train_fsoco.py`. Set `MAX_TRAIN_IMAGES` and `MAX_VALIDATION_IMAGES`
to small values such as 32 and 12 for a quick proof of concept, or to `None`
to use the complete splits. The current settings use the full splits, two
epochs, a 262,144-pixel limit per image, and batch size 8.

Each completed epoch saves `last.pt` (model, optimizer, AMP scaler, and history)
and updates `best.pt`. To continue training, set `FSOCO_RESUME_FROM` to a
`last.pt` checkpoint before launching the script. `EPOCHS` is the number of
additional epochs for that launch. A fresh local run does not resume unless
you explicitly set that variable.

The run writes `best.pt`, `last.pt`, `loss_history.csv`, and validation images
under `outputs/fsoco_training_poc/`. Green boxes are labels; red boxes are
predictions. Two epochs confirm the pipeline works together, but are not
enough training to judge detector quality.

## Run it on Kaggle

Create a private Kaggle Dataset for the FSOCO folder and another for this
project's code (or use a GitHub checkout). Do not include `.venv`, local
outputs, or a second copy of the image dataset in the code upload. Create a
Kaggle Notebook, attach both datasets, and select a GPU in the Notebook's
Settings. Kaggle makes attached sources available under `/kaggle/input`, which
is read-only; keep training outputs under `/kaggle/working`.

In a notebook cell, inspect the mounted folder names and set the two paths:

```python
from pathlib import Path
import os
import subprocess
import sys
import torch

print("GPU available:", torch.cuda.is_available())
print(*Path("/kaggle/input").iterdir(), sep="\n")

CODE_ROOT = Path("/kaggle/input/yolo-from-scratch-code")
DATASET_ROOT = Path("/kaggle/input/fsoco-dataset/fsoco_bounding_boxes_train")
os.environ["FSOCO_DATASET_ROOT"] = str(DATASET_ROOT)
os.environ["FSOCO_OUTPUT_DIR"] = "/kaggle/working/fsoco_training_poc"
# To resume, attach a previous run's Notebook Output and point to its last.pt:
# os.environ["FSOCO_RESUME_FROM"] = "/kaggle/input/previous-run/fsoco_training_poc/last.pt"

subprocess.run([sys.executable, str(CODE_ROOT / "scripts" / "train_fsoco.py")], check=True)
```

Change the example paths to match the names shown in `/kaggle/input`. The data
path should point to the directory whose immediate children are team folders;
the code path should contain `scripts`, `models`, `data`, and `configs`. The
split file is read from the code dataset. Save a notebook version with output
enabled when training finishes to preserve the checkpoint and logs. Add that
Notebook Output as an input to a later run and set `FSOCO_RESUME_FROM` to its
`last.pt` to continue from the next epoch.

## Dataset direction

The default configuration uses 80 classes so it can later train on COCO. For a
cone experiment, the FSOCO model predicts a single `cone` class while the
original five labels are preserved for a later classifier. The architecture and checkpoints have no
machine-specific paths, so the same source tree works on the local RTX 4070 Ti
and a rented GPU instance.
