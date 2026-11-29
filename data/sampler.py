"""Shape-aware batches interleaved across source teams and temporal chunks."""

from __future__ import annotations

import random
from collections import defaultdict, deque
from typing import Iterator

from torch.utils.data import Sampler

from .fsoco import FSOCOTrainDataset, target_shape


class FSOCOBatchSampler(Sampler[list[int]]):
    """Shuffle every epoch while keeping batch images stack-compatible.

    Samples are grouped by transformed size, interleaved across team/sequence/
    ten-frame chunk queues, split into batches, then batch order is shuffled.
    Every sample is yielded once; partial final batches are retained by default.
    """

    def __init__(self, dataset: FSOCOTrainDataset, batch_size: int, *, seed: int = 42, drop_last: bool = False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset, self.batch_size, self.seed, self.drop_last = dataset, batch_size, seed, drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        count = len(self.dataset)
        return count // self.batch_size if self.drop_last else (count + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        buckets = defaultdict(lambda: defaultdict(list))
        for dataset_index, record_index in enumerate(self.dataset.indices):
            record = self.dataset.data.records[record_index]
            queue_key = (record.team, record.sequence, record.sequence_chunk)
            shape = target_shape(record.width, record.height, self.dataset.max_pixels, self.dataset.stride)
            buckets[shape][queue_key].append(dataset_index)
        batches = []
        shapes = list(buckets)
        rng.shuffle(shapes)
        for shape in shapes:
            queues = list(buckets[shape].values())
            for queue in queues:
                rng.shuffle(queue)
            rng.shuffle(queues)
            active = deque(deque(queue) for queue in queues)
            interleaved = []
            while active:
                queue = active.popleft()
                interleaved.append(queue.popleft())
                if queue:
                    active.append(queue)
            for start in range(0, len(interleaved), self.batch_size):
                batch = interleaved[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        rng.shuffle(batches)
        yield from batches
