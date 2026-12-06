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
FSOCO head predicts direct left/top/right/bottom distances plus a cone-class
logit at each location. It uses `reg_max=1`, so the box head is DFL-free like
YOLO26. Its loss uses task-aligned matching, small-target-aware candidate
assignment, class BCE, CIoU box regression, and normalized L1 distance loss,
implemented in this repository without importing Ultralytics. This adapts the
YOLO26 detection-loss ideas to our custom one-class, stride-4/8/16 model; it is
not a full YOLO26 clone with its dual-head progressive-loss training recipe.

The FSOCO model defaults are in `configs/model_fsoco.yaml` and match the
`FSOCOConeDetector` constructor. The training script loads this configuration;
environment variables override its values for notebook runs.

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
to use the complete splits. Local defaults use the full splits, two epochs, a
262,144-pixel limit per image, and batch size 64. For a full Kaggle run, use
the notebook below to set a longer total target and divide it into saved
chunks.

Each completed epoch saves `last_epoch.pt` (model, optimizer, AMP scaler, and history)
and updates `best.pt`. To continue training, set `FSOCO_RESUME_FROM` to a
`last_epoch.pt` checkpoint before launching the script. `EPOCHS` is the number of
additional epochs for that launch. A fresh local run does not resume unless
you explicitly set that variable.

The run writes `best.pt`, `last.pt`, `loss_history.csv`, and validation images
under `outputs/fsoco_training_poc/`. Green boxes are labels; red boxes are
predictions. Two epochs confirm the pipeline works together, but are not
enough training to judge detector quality.

## Run full training on Kaggle

Use [kaggle_train_fsoco.ipynb](kaggle_train_fsoco.ipynb) as the Kaggle Notebook.
Attach the FSOCO dataset, enable a GPU, set `DATASET_ROOT` to the folder whose
immediate children are team folders, and run. The notebook has no epoch-count
cap by default. It runs until a configurable wall-clock safety margin, saves
`last_epoch.pt` and `best.pt` after every epoch, then exits cleanly so the
Notebook Version can preserve the outputs. Attach that Notebook Output to the
next run; the notebook finds `last_epoch.pt` and resumes. Kaggle's attached
inputs are read-only, so checkpoints are saved under `/kaggle/working` and
preserved through completed Notebook Versions.

## Grayscale experiment

The grayscale branch has a separate profile at
`configs/model_fsoco_grayscale.yaml` and a separate Kaggle notebook at
`kaggle_train_fsoco_grayscale.ipynb`. It uses one-channel input and begins with
the standard convolution blocks so its results can be compared with the RGB
model. The assignment and loss are unchanged. An optional
`depthwise_separable` convolution style is available for a later architecture
comparison; set `CONV_STYLE = "depthwise_separable"` in the notebook to use it.
Edit `TEST_TEAMS` there to choose held-out teams. The six validation teams
remain fixed, and the remaining teams are used for training. If you change the
test list after a run, change `OUTPUT_DIR` to a new folder so it starts from
scratch instead of resuming a checkpoint trained with a different split.

## Dataset direction

The default configuration uses 80 classes so it can later train on COCO. For a
cone experiment, the FSOCO model predicts a single `cone` class while the
original five labels are preserved for a later classifier. The architecture and checkpoints have no
machine-specific paths, so the same source tree works on the local RTX 4070 Ti
and a rented GPU instance.
