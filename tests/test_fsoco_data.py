"""Tests for FSOCO parsing, box transforms, and sequence-aware batches."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from data.fsoco import FSOCOData, FSOCOTrainDataset, collate_fsoco, target_shape
from data.sampler import FSOCOBatchSampler


class FSOCODataTests(unittest.TestCase):
    def make_dataset(self, root: Path, teams: int = 2, frames: int = 20) -> None:
        for team_number in range(teams):
            team = f"team{team_number}"
            image_dir, ann_dir = root / team / "img", root / team / "ann"
            image_dir.mkdir(parents=True)
            ann_dir.mkdir(parents=True)
            for frame_number in range(frames):
                image_name = f"cam_{frame_number:05d}.png"
                Image.new("RGB", (96, 64), (20 + frame_number, 30, 40)).save(image_dir / image_name)
                annotation = {
                    "size": {"width": 96, "height": 64},
                    "objects": [{
                        "classTitle": "blue_cone",
                        "points": {"exterior": [[10, 12], [30, 48]], "interior": []},
                    }],
                }
                (ann_dir / f"{image_name}.json").write_text(json.dumps(annotation), encoding="utf-8")

    def test_target_shape_preserves_ratio_and_rounds_canvas(self) -> None:
        height, width = target_shape(2872, 920, max_pixels=1_000_000, stride=32)
        self.assertEqual((height % 32, width % 32), (0, 0))
        scale = (1_000_000 / (2872 * 920)) ** 0.5
        self.assertGreaterEqual(height * width, round(2872 * scale) * round(920 * scale))
        self.assertLessEqual(height * width, 1_050_000)
        self.assertAlmostEqual(width / height, 2872 / 920, delta=0.04)

    def test_reader_retains_classes_and_batches_across_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            data = FSOCOData(root, chunk_size=10)
            self.assertEqual(len(data.records), 40)
            self.assertEqual(data.teams, ("team0", "team1"))
            self.assertEqual(data.records[0].original_classes, ("blue_cone",))

            dataset = FSOCOTrainDataset(data, max_pixels=8192, stride=32)
            first = dataset[0]
            self.assertEqual(tuple(first["image"].shape), (3, 64, 96))
            self.assertEqual(tuple(first["boxes"].shape), (1, 4))
            self.assertEqual(tuple(first["labels"].tolist()), (0,))
            self.assertAlmostEqual(first["boxes"][0, 0].item(), 10.0)
            self.assertEqual(first["original_classes"], ("blue_cone",))

            sampler = FSOCOBatchSampler(dataset, batch_size=4, seed=13)
            epoch_zero = list(sampler)
            flattened = [index for batch in epoch_zero for index in batch]
            self.assertCountEqual(flattened, list(range(len(dataset))))
            for batch in epoch_zero:
                if len(batch) == 4:
                    chunks = {data.records[dataset.indices[i]].sequence_chunk for i in batch}
                    self.assertGreater(len(chunks), 1)
            sample_batch = collate_fsoco([dataset[i] for i in epoch_zero[0]])
            self.assertEqual(sample_batch["images"].shape[0], len(epoch_zero[0]))
            sampler.set_epoch(1)
            self.assertNotEqual(epoch_zero, list(sampler))


if __name__ == "__main__":
    unittest.main()
