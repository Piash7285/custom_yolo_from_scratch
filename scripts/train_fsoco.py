"""End-to-end FSOCO cone detector training run.

Edit the settings below, then run: .venv\\Scripts\\python.exe scripts\\train_fsoco.py
Set MAX_TRAIN_IMAGES and MAX_VALIDATION_IMAGES to None to use complete splits.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from collections import deque, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.fsoco import FSOCOData, FSOCOTrainDataset, collate_fsoco
from data.sampler import FSOCOBatchSampler
from models import FSOCOConeDetector
from models.fsoco_loss import (
    LOSS_VERSION,
    REG_MAX,
    STRIDES,
    decode_box_distances,
    flatten_predictions,
    fsoco_detection_loss,
    make_anchors,
)


# Local defaults; the Kaggle notebook can override these through environment variables.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_PATH = Path(os.environ.get("FSOCO_MODEL_CONFIG", PROJECT_ROOT / "configs" / "model_fsoco.yaml"))
MODEL_CONFIG = yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
DATASET_ROOT = Path(os.environ.get("FSOCO_DATASET_ROOT", PROJECT_ROOT / "fsoco_bounding_boxes_train"))
SPLIT_FILE = Path(os.environ.get("FSOCO_SPLIT_FILE", PROJECT_ROOT / "configs" / "fsoco_split.json"))
OUTPUT_DIR = Path(os.environ.get("FSOCO_OUTPUT_DIR", PROJECT_ROOT / "outputs" / "fsoco_training_poc"))
RESUME_FROM = Path(os.environ["FSOCO_RESUME_FROM"]) if os.environ.get("FSOCO_RESUME_FROM") else None


def optional_int_setting(name: str, default: int | None) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return default
    return None if value.strip().lower() in ("", "none") else int(value)


def optional_float_setting(name: str, default: float | None) -> float | None:
    value = os.environ.get(name)
    if value is None:
        return default
    return None if value.strip().lower() in ("", "none") else float(value)


EPOCHS = optional_int_setting("FSOCO_EPOCHS", 2)  # None means no epoch-count cap
TOTAL_EPOCHS = optional_int_setting("FSOCO_TOTAL_EPOCHS", None)
MAX_RUN_HOURS = optional_float_setting("FSOCO_MAX_RUN_HOURS", None)
FINISH_BUFFER_MINUTES = int(os.environ.get("FSOCO_FINISH_BUFFER_MINUTES", "60"))
MIN_EPOCH_ESTIMATE_MINUTES = int(os.environ.get("FSOCO_MIN_EPOCH_ESTIMATE_MINUTES", "60"))
AUTO_RESUME = os.environ.get("FSOCO_AUTO_RESUME", "false").strip().lower() in ("1", "true", "yes")
MAX_TRAIN_IMAGES = optional_int_setting("FSOCO_MAX_TRAIN_IMAGES", None)
MAX_VALIDATION_IMAGES = optional_int_setting("FSOCO_MAX_VALIDATION_IMAGES", None)
MAX_PIXELS = int(os.environ.get("FSOCO_MAX_PIXELS", "262144"))
BATCH_SIZE = int(os.environ.get("FSOCO_BATCH_SIZE", "64"))
LEARNING_RATE = float(os.environ.get("FSOCO_LEARNING_RATE", "0.001"))
WEIGHT_DECAY = float(os.environ.get("FSOCO_WEIGHT_DECAY", "0.0005"))
RANDOM_SEED = int(os.environ.get("FSOCO_RANDOM_SEED", "42"))
NUM_WORKERS = int(os.environ.get("FSOCO_NUM_WORKERS", "0"))
PREVIEW_COUNT = int(os.environ.get("FSOCO_PREVIEW_COUNT", "6"))
VALIDATION_SCORE_THRESHOLD = float(os.environ.get("FSOCO_VAL_SCORE_THRESHOLD", "0.25"))
VALIDATION_IOU_THRESHOLD = float(os.environ.get("FSOCO_VAL_IOU_THRESHOLD", "0.50"))
MODEL_WIDTH = float(os.environ.get("FSOCO_MODEL_WIDTH", str(MODEL_CONFIG.get("width_multiplier", 0.5))))
MODEL_DEPTH = int(os.environ.get("FSOCO_MODEL_DEPTH", str(MODEL_CONFIG.get("depth", 1))))
NECK_CHANNELS = int(os.environ.get("FSOCO_NECK_CHANNELS", str(MODEL_CONFIG.get("neck_channels", 64))))
INPUT_CHANNELS = int(os.environ.get("FSOCO_INPUT_CHANNELS", str(MODEL_CONFIG.get("input_channels", 3))))
CONV_STYLE = os.environ.get("FSOCO_CONV_STYLE", str(MODEL_CONFIG.get("conv_style", "standard")))


def choose_diverse_records(data: FSOCOData, indexes, limit: int | None, seed: int):
    """Take a deterministic, round-robin sample across team/sequence chunks."""
    if limit is None or limit >= len(indexes):
        return tuple(indexes)
    queues = defaultdict(list)
    for index in indexes:
        record = data.records[index]
        queues[(record.team, record.sequence, record.sequence_chunk)].append(index)
    rng = random.Random(seed)
    active_queues = list(queues.values())
    for queue in active_queues:
        rng.shuffle(queue)
    rng.shuffle(active_queues)
    active = deque(deque(queue) for queue in active_queues)
    chosen = []
    while active and len(chosen) < limit:
        queue = active.popleft()
        chosen.append(queue.popleft())
        if queue:
            active.append(queue)
    return tuple(chosen)


def box_iou(box_a, box_b) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return intersection / max(area_a + area_b - intersection, 1e-6)


def decode_predictions(
    outputs, image_index: int, score_threshold: float = 0.10,
    nms_iou_threshold: float = 0.50, max_detections: int = 20,
):
    """Decode direct-distance boxes and apply class-agnostic NMS for previewing."""
    box_distances, class_logits = flatten_predictions(outputs)
    anchors, stride_tensor = make_anchors(outputs, STRIDES)
    boxes = decode_box_distances(box_distances, anchors, stride_tensor)[image_index]
    scores = class_logits[image_index].float().sigmoid()
    scores, indexes = scores.topk(min(300, scores.numel()))
    keep = scores >= score_threshold
    scores, indexes = scores[keep], indexes[keep]
    candidates = [(float(score), box.tolist()) for score, box in zip(scores.cpu(), boxes[indexes].cpu())]
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []
    while candidates and len(selected) < max_detections:
        score, box = candidates.pop(0)
        selected.append((score, box))
        candidates = [
            (other_score, other) for other_score, other in candidates
            if box_iou(box, other) < nms_iou_threshold
        ]
    return selected


def count_detection_matches(predictions, ground_truth_boxes, iou_threshold: float):
    """Count greedy one-to-one matches for a single-class image."""
    matched_ground_truth = set()
    true_positives = false_positives = 0
    for _, prediction in predictions:
        available = [
            (index, box_iou(prediction, target))
            for index, target in enumerate(ground_truth_boxes)
            if index not in matched_ground_truth
        ]
        best_index, best_iou = max(available, key=lambda pair: pair[1], default=(-1, 0.0))
        if best_iou >= iou_threshold:
            matched_ground_truth.add(best_index)
            true_positives += 1
        else:
            false_positives += 1
    return true_positives, false_positives, len(ground_truth_boxes)


def save_previews(model, dataset, device):
    """Save a few original-size validation images with labels and predictions."""
    preview_dir = OUTPUT_DIR / "validation_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        preview_indexes = tqdm(range(min(PREVIEW_COUNT, len(dataset))), desc="Saving previews", unit="image",
                                file=sys.stdout, dynamic_ncols=True)
        for sample_index in preview_indexes:
            sample = dataset[sample_index]
            image_tensor = sample["image"].unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(image_tensor)
            predictions = decode_predictions(outputs, 0)
            image = Image.open(sample["image_path"]).convert("RGB")
            draw = ImageDraw.Draw(image)
            scale = sample["scale"]
            for box in sample["boxes"].tolist():
                x1, y1, x2, y2 = (coordinate / scale for coordinate in box)
                draw.rectangle((x1, y1, x2, y2), outline="#00ff55", width=3)
                draw.text((x1, max(0, y1 - 14)), "label", fill="#00ff55")
            for score, box in predictions:
                x1, y1, x2, y2 = (coordinate / scale for coordinate in box)
                x1, x2 = min(max(x1, 0), image.width), min(max(x2, 0), image.width)
                y1, y2 = min(max(y1, 0), image.height), min(max(y2, 0), image.height)
                draw.rectangle((x1, y1, x2, y2), outline="#ff3030", width=2)
                draw.text((x1, max(0, y1 - 14)), f"cone {score:.2f}", fill="#ff3030")
            if not predictions:
                draw.text((16, 16), "No prediction above 0.10 confidence", fill="#ff3030")
            image.save(preview_dir / f"{sample_index + 1:02d}_{sample['team']}_{sample['frame_number']}.jpg")


def run_epoch(model, loader, device, description, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sums = torch.zeros(4, dtype=torch.float64)
    batch_count = positive_count = 0
    true_positives = false_positives = ground_truth_count = 0
    progress = tqdm(loader, desc=description, unit="batch", leave=True, dynamic_ncols=True,
                    file=sys.stdout)
    for batch in progress:
        images = batch["images"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(images)
            loss, class_loss, box_loss, distance_loss, positives = fsoco_detection_loss(
                outputs, batch["boxes"], images.shape[-2], images.shape[-1]
            )
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                for image_index, target_boxes in enumerate(batch["boxes"]):
                    predictions = decode_predictions(
                        outputs, image_index, score_threshold=VALIDATION_SCORE_THRESHOLD,
                        nms_iou_threshold=VALIDATION_IOU_THRESHOLD, max_detections=20,
                    )
                    counts = count_detection_matches(
                        predictions, target_boxes.tolist(), VALIDATION_IOU_THRESHOLD
                    )
                    true_positives += counts[0]
                    false_positives += counts[1]
                    ground_truth_count += counts[2]
        loss_sums += torch.tensor(
            [loss.item(), class_loss.item(), box_loss.item(), distance_loss.item()], dtype=torch.float64
        )
        batch_count += 1
        positive_count += positives
        postfix = dict(
            avg_loss=f"{loss_sums[0].item() / batch_count:.3f}",
            batch_loss=f"{loss.item():.3f}", assigned=positive_count,
            cls=f"{class_loss.item():.3f}", box=f"{box_loss.item():.3f}", l1=f"{distance_loss.item():.3f}",
        )
        if not training:
            precision = true_positives / max(true_positives + false_positives, 1)
            recall = true_positives / max(ground_truth_count, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            postfix.update(p=f"{precision:.1%}", r=f"{recall:.1%}", f1=f"{f1:.1%}")
        progress.set_postfix(postfix)
    if batch_count == 0:
        raise RuntimeError("The data loader produced no batches.")
    metrics = None
    if not training:
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(ground_truth_count, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        metrics = (precision, recall, f1)
    return (loss_sums / batch_count).tolist(), positive_count, metrics


def save_checkpoint(path: Path, checkpoint: dict):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def warm_start_compatible_weights(model, saved_checkpoint):
    """Reuse compatible feature weights from the previous five-channel head model."""
    old_state = saved_checkpoint.get("model_state_dict", {})
    current_state = model.state_dict()
    compatible = {
        name: value for name, value in old_state.items()
        if name in current_state
        and value.shape == current_state[name].shape
        and name.startswith(("backbone.", "neck.", "head.stems."))
    }
    model.load_state_dict(compatible, strict=False)
    print(
        f"Warm-started {len(compatible)} compatible backbone/neck/stem tensors; "
        "optimizer and epoch count restart for the new YOLO26-style loss.",
        flush=True,
    )


def main():
    script_started = time.perf_counter()
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    print("Reading annotations and building team split...", flush=True)

    split_config = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    requested_test_teams = os.environ.get("FSOCO_TEST_TEAMS")
    if requested_test_teams is not None:
        requested_test_teams = json.loads(requested_test_teams)
        if (not isinstance(requested_test_teams, list)
                or not requested_test_teams
                or not all(isinstance(team, str) for team in requested_test_teams)):
            raise ValueError("FSOCO_TEST_TEAMS must be a non-empty JSON list of team names")
        if len(set(requested_test_teams)) != len(requested_test_teams):
            raise ValueError("FSOCO_TEST_TEAMS contains duplicate team names")
        available_team_dirs = {
            path.name for path in DATASET_ROOT.iterdir()
            if path.is_dir() and (path / "img").is_dir() and (path / "ann").is_dir()
        }
        validation_teams = set(split_config["validation_teams"])
        test_teams = set(requested_test_teams)
        overlap = validation_teams & test_teams
        if overlap:
            raise ValueError(f"Test teams overlap the fixed validation split: {sorted(overlap)}")
        unknown = test_teams - available_team_dirs
        if unknown:
            raise ValueError(f"Unknown test teams: {sorted(unknown)}")
        split_config["test_teams"] = sorted(test_teams)
        split_config["train_teams"] = sorted(available_team_dirs - validation_teams - test_teams)
        if not split_config["train_teams"]:
            raise ValueError("The selected test teams leave no teams for training")
        print("Team split override:", flush=True)
        print(f"  train: {', '.join(split_config['train_teams'])}", flush=True)
        print(f"  validation: {', '.join(sorted(validation_teams))}", flush=True)
        print(f"  test: {', '.join(split_config['test_teams'])}", flush=True)
    if MAX_TRAIN_IMAGES is None or MAX_VALIDATION_IMAGES is None:
        images_per_team = None
    else:
        images_per_team = max(
            math.ceil(MAX_TRAIN_IMAGES / len(split_config["train_teams"])),
            math.ceil(MAX_VALIDATION_IMAGES / len(split_config["validation_teams"])),
            1,
        )
    data = FSOCOData(DATASET_ROOT, chunk_size=10, lazy_annotations=True,
                     max_images_per_team=images_per_team, seed=RANDOM_SEED, progress=True)
    split = data.split_by_team(set(split_config["validation_teams"]), set(split_config["test_teams"]))
    missing_train_teams = set(split_config["train_teams"]) - set(data.teams)
    if missing_train_teams:
        raise ValueError(f"Training teams missing from dataset: {sorted(missing_train_teams)}")

    train_indices = choose_diverse_records(data, split["train"], MAX_TRAIN_IMAGES, RANDOM_SEED)
    val_indices = choose_diverse_records(data, split["validation"], MAX_VALIDATION_IMAGES, RANDOM_SEED + 1)
    train_data = FSOCOTrainDataset(data, train_indices, max_pixels=MAX_PIXELS, stride=32,
                                   input_channels=INPUT_CHANNELS)
    val_data = FSOCOTrainDataset(data, val_indices, max_pixels=MAX_PIXELS, stride=32,
                                 input_channels=INPUT_CHANNELS)
    batch_sampler = FSOCOBatchSampler(train_data, BATCH_SIZE, seed=RANDOM_SEED)
    val_batch_sampler = FSOCOBatchSampler(val_data, BATCH_SIZE, seed=RANDOM_SEED + 99)
    train_loader = DataLoader(train_data, batch_sampler=batch_sampler, num_workers=NUM_WORKERS,
                              collate_fn=collate_fsoco, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_sampler=val_batch_sampler, num_workers=NUM_WORKERS,
                            collate_fn=collate_fsoco, pin_memory=device.type == "cuda")

    print(f"Samples: train {len(train_data)} (selected from {len(split['train'])} indexed), "
          f"validation {len(val_data)} (selected from {len(split['validation'])} indexed), "
          f"test held out ({len(split['test'])} indexed)", flush=True)
    print(f"Run: {EPOCHS} additional epochs; batch size {BATCH_SIZE}; "
          f"max {MAX_PIXELS:,} pixels per image; learning rate {LEARNING_RATE:g}", flush=True)
    model = FSOCOConeDetector(width_multiplier=MODEL_WIDTH, depth=MODEL_DEPTH,
                              neck_channels=NECK_CHANNELS, input_channels=INPUT_CHANNELS,
                              conv_style=CONV_STYLE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history_path = OUTPUT_DIR / "loss_history.csv"
    start_epoch = 0
    best_val_loss = float("inf")
    history_rows = []
    resume_from = RESUME_FROM
    if resume_from is None and AUTO_RESUME:
        local_checkpoints = (OUTPUT_DIR / "last_epoch.pt", OUTPUT_DIR / "last.pt")
        resume_from = next((path for path in local_checkpoints if path.is_file()), None)
    architecture = {"model_width": MODEL_WIDTH, "model_depth": MODEL_DEPTH,
                    "neck_channels": NECK_CHANNELS, "strides": list(STRIDES),
                    "num_classes": 1, "reg_max": REG_MAX,
                    "input_channels": INPUT_CHANNELS, "conv_style": CONV_STYLE}
    evaluation_settings = {
        "validation_score_threshold": VALIDATION_SCORE_THRESHOLD,
        "validation_iou_threshold": VALIDATION_IOU_THRESHOLD,
    }
    team_split = {"train_teams": sorted({data.records[index].team for index in split["train"]}),
                  "validation_teams": sorted({data.records[index].team for index in split["validation"]}),
                  "test_teams": sorted({data.records[index].team for index in split["test"]})}
    if resume_from is not None:
        if not resume_from.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}")
        saved = torch.load(resume_from, map_location="cpu", weights_only=True)
        saved_settings = saved.get("settings", {})
        saved_stem = saved.get("model_state_dict", {}).get("backbone.stem.conv.weight")
        saved_input_channels = saved_settings.get(
            "input_channels", int(saved_stem.shape[1]) if saved_stem is not None else 3
        )
        if int(saved_input_channels) != INPUT_CHANNELS:
            raise ValueError(
                f"Checkpoint expects {saved_input_channels} input channel(s), but this run uses "
                f"{INPUT_CHANNELS}. Start grayscale from scratch or choose a matching checkpoint."
            )
        if saved_settings.get("conv_style", "standard") != CONV_STYLE:
            raise ValueError(
                f"Checkpoint convolution style is {saved_settings.get('conv_style', 'standard')!r}, "
                f"but this run uses {CONV_STYLE!r}. Choose a matching checkpoint."
            )
        if saved.get("loss_version") != LOSS_VERSION:
            warm_start_compatible_weights(model, saved)
        else:
            for setting, value in architecture.items():
                if setting in saved_settings and saved_settings[setting] != value:
                    raise ValueError(f"Checkpoint {setting} is {saved_settings[setting]}, but this run uses {value}")
            for setting, value in team_split.items():
                if setting in saved_settings and saved_settings[setting] != value:
                    raise ValueError(f"Checkpoint {setting} differs from this run; use a fresh output folder to change teams")
            for setting, value in evaluation_settings.items():
                if setting in saved_settings and saved_settings[setting] != value:
                    raise ValueError(f"Checkpoint {setting} differs from this run; use matching metric thresholds")
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = LEARNING_RATE
                parameter_group["weight_decay"] = WEIGHT_DECAY
            if "scaler_state_dict" in saved:
                scaler.load_state_dict(saved["scaler_state_dict"])
            start_epoch = int(saved["epoch"])
            best_val_loss = float(saved.get("best_val_loss", saved.get("validation_loss", float("inf"))))
            history_rows = [
                tuple(row) + ("",) * max(0, 13 - len(row))
                for row in saved.get("history", [])
            ]
            if not history_rows:
                previous_history = resume_from.parent / history_path.name
                if previous_history.is_file():
                    with previous_history.open("r", newline="", encoding="utf-8") as old_file:
                        for row in csv.DictReader(old_file):
                            history_rows.append((
                                row["epoch"], row["train_loss"], row.get("train_class", ""),
                             row["train_box"], row.get("train_distance", ""), row["validation_loss"],
                                row.get("validation_class", ""), row["validation_box"],
                                row.get("validation_distance", ""), row["train_positive_assignments"],
                                row.get("validation_precision", ""), row.get("validation_recall", ""),
                                row.get("validation_f1", ""),
                            ))
            print(f"Resuming from {resume_from} (completed epoch {start_epoch})", flush=True)

    started = time.time()
    epoch = start_epoch
    epochs_this_run = 0
    last_epoch_seconds = None
    while True:
        if EPOCHS is not None and epochs_this_run >= EPOCHS:
            print(f"Completed this run's {EPOCHS} epoch limit.", flush=True)
            break
        if TOTAL_EPOCHS is not None and epoch >= TOTAL_EPOCHS:
            print(f"Reached the total target of {TOTAL_EPOCHS} epochs.", flush=True)
            break
        if MAX_RUN_HOURS is not None:
            elapsed = time.perf_counter() - script_started
            minimum_epoch_seconds = MIN_EPOCH_ESTIMATE_MINUTES * 60
            estimated_epoch_seconds = max(last_epoch_seconds or 0, minimum_epoch_seconds)
            finish_buffer_seconds = FINISH_BUFFER_MINUTES * 60
            if elapsed + estimated_epoch_seconds + finish_buffer_seconds >= MAX_RUN_HOURS * 3600:
                print("Stopping before the session safety limit so this run can finish and save its outputs.", flush=True)
                break

        epoch_label = str(epoch + 1) if TOTAL_EPOCHS is None else f"{epoch + 1}/{TOTAL_EPOCHS}"
        epoch_started = time.perf_counter()
        print(f"\n{'=' * 12} Epoch {epoch_label} {'=' * 12}", flush=True)
        print(f"Training: {len(train_data):,} images, {len(train_loader):,} batches", flush=True)
        batch_sampler.set_epoch(epoch)
        train_losses, positive_count, _ = run_epoch(
            model, train_loader, device, f"Train {epoch_label}", optimizer, scaler
        )
        print(f"Validation: {len(val_data):,} images, {len(val_loader):,} batches", flush=True)
        validation_losses, _, validation_metrics = run_epoch(
            model, val_loader, device, f"Validate {epoch_label}"
        )
        precision, recall, f1 = validation_metrics
        history_rows.append((epoch + 1, *train_losses, *validation_losses, positive_count,
                             precision, recall, f1))
        with history_path.open("w", newline="", encoding="utf-8") as history_file:
            writer = csv.writer(history_file)
            writer.writerow(("epoch", "train_loss", "train_class", "train_box", "train_distance",
                             "validation_loss", "validation_class", "validation_box", "validation_distance",
                             "train_positive_assignments", "validation_precision",
                             "validation_recall", "validation_f1"))
            writer.writerows(history_rows)

        is_best = validation_losses[0] < best_val_loss
        if is_best:
            best_val_loss = validation_losses[0]
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "validation_loss": validation_losses[0],
            "best_val_loss": best_val_loss,
            "history": history_rows,
            "loss_version": LOSS_VERSION,
            "settings": {"max_pixels": MAX_PIXELS, "loss_version": LOSS_VERSION,
                         "model_config": str(MODEL_CONFIG_PATH), **architecture, **team_split,
                         **evaluation_settings},
        }
        save_checkpoint(OUTPUT_DIR / "last_epoch.pt", checkpoint)
        if is_best:
            save_checkpoint(OUTPUT_DIR / "best.pt", checkpoint)
        epoch_seconds = time.perf_counter() - epoch_started
        print(f"Completed epoch {epoch_label} in {epoch_seconds:.1f}s", flush=True)
        print(f"  Train loss: {train_losses[0]:.4f} "
              f"(class {train_losses[1]:.4f}, CIoU box {train_losses[2]:.4f}, normalized L1 {train_losses[3]:.4f})", flush=True)
        print(f"  Val loss:   {validation_losses[0]:.4f} "
              f"(class {validation_losses[1]:.4f}, CIoU box {validation_losses[2]:.4f}, normalized L1 {validation_losses[3]:.4f})", flush=True)
        print(f"  Val detection @score {VALIDATION_SCORE_THRESHOLD:.2f}, IoU {VALIDATION_IOU_THRESHOLD:.2f}: "
              f"precision {precision:.1%}, recall {recall:.1%}, F1 {f1:.1%}", flush=True)
        print(f"  Ground-truth boxes assigned: {positive_count:,}; best val loss: {best_val_loss:.4f}", flush=True)
        print(f"  Checkpoints: {OUTPUT_DIR / 'last_epoch.pt'} and {OUTPUT_DIR / 'best.pt'}", flush=True)
        last_epoch_seconds = epoch_seconds
        epoch += 1
        epochs_this_run += 1

    save_previews(model, val_data, device)
    print(f"Finished in {(time.time() - started) / 60:.1f} min", flush=True)
    print(f"Latest checkpoint: {OUTPUT_DIR / 'last_epoch.pt'}", flush=True)
    print(f"Best checkpoint: {OUTPUT_DIR / 'best.pt'}", flush=True)
    print(f"Loss log: {history_path}", flush=True)
    print(f"Validation previews: {OUTPUT_DIR / 'validation_previews'}", flush=True)


if __name__ == "__main__":
    main()
