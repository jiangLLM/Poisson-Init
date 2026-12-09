"""Deterministic seeded training and validation batches over uint16 token shards.

Natural text is stored as a contiguous `uint16` token stream across shards listed in `meta.json`
(produced by `python -m poisson_init.prepare_data`). Training rows are windows of `seq_len + 1`
tokens starting at multiples of `seq_len`, visited in a deterministic seeded permutation so every
method with the same seed observes the exact same batch sequence and resuming requires no loader state.
"""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


class TokenShards:
    def __init__(self, files: list[Path]):
        non_empty = [Path(f) for f in files if Path(f).stat().st_size > 0]
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in non_empty]
        self.starts = np.cumsum([0] + [len(a) for a in self.arrays])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def read(self, start: int, length: int) -> np.ndarray:
        if length < 0:
            raise ValueError(f"length must be >= 0, got {length}")
        if start < 0 or start + length > len(self):
            raise IndexError(f"requested token slice [{start}, {start + length}) exceeds total shard length {len(self)}")
        out = np.empty(length, dtype=np.int64)
        filled = 0
        while filled < length:
            pos = start + filled
            i = int(np.searchsorted(self.starts, pos, side="right")) - 1
            a = self.arrays[i]
            off = pos - int(self.starts[i])
            take = min(length - filled, len(a) - off)
            out[filled : filled + take] = a[off : off + take]
            filled += take
        return out


def load_meta(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text())


@dataclass
class Batch:
    inputs: torch.Tensor
    targets: torch.Tensor
    loss_mask: torch.Tensor | None = None

    def to(self, device: torch.device) -> "Batch":
        mask = None if self.loss_mask is None else self.loss_mask.to(device, non_blocking=True)
        return Batch(
            self.inputs.to(device, non_blocking=True),
            self.targets.to(device, non_blocking=True),
            mask,
        )

    def pin(self) -> "Batch":
        mask = None if self.loss_mask is None else self.loss_mask.pin_memory()
        return Batch(self.inputs.pin_memory(), self.targets.pin_memory(), mask)


def _batch(rows: list[np.ndarray]) -> Batch:
    tokens = torch.from_numpy(np.stack(rows))
    return Batch(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous(), None)


class TrainBatches:
    def __init__(
        self,
        data_dir: Path,
        seq_len: int,
        micro_batch: int,
        n_micro: int,
        rank: int,
        world: int,
        seed: int,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        meta = load_meta(data_dir)
        self.tokens = TokenShards([Path(data_dir) / f for f in meta["train"]])
        self.seq_len, self.micro_batch, self.n_micro = seq_len, micro_batch, n_micro
        self.rank, self.world, self.seed = rank, world, seed
        self.n_rows = (len(self.tokens) - 1) // seq_len
        if self.n_rows < 1:
            raise ValueError(f"{data_dir} holds fewer than seq_len + 1 training tokens")
        self.perm = np.random.default_rng(seed).permutation(self.n_rows)

    def slot(self, step: int, micro: int, i: int) -> int:
        return ((step * self.n_micro + micro) * self.world + self.rank) * self.micro_batch + i

    def get(self, step: int, micro: int) -> Batch:
        rows = [
            self.tokens.read(int(self.perm[self.slot(step, micro, i) % self.n_rows]) * self.seq_len, self.seq_len + 1)
            for i in range(self.micro_batch)
        ]
        return _batch(rows)


class Prefetcher:
    """Builds the next `depth` training micro-batches in a background thread in `(step, micro)` order."""

    def __init__(self, batches: TrainBatches, start: int, stop: int, pin: bool, depth: int = 2):
        self.batches, self.pin = batches, pin
        self.keys = ((s, m) for s in range(start, stop) for m in range(batches.n_micro))
        self.pool = ThreadPoolExecutor(1)
        self.queue: deque = deque()
        for _ in range(depth):
            self._submit()

    def __enter__(self) -> "Prefetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _submit(self) -> None:
        key = next(self.keys, None)
        if key is not None:
            self.queue.append((key, self.pool.submit(self._load, key)))

    def _load(self, key: tuple[int, int]) -> Batch:
        b = self.batches.get(*key)
        return b.pin() if self.pin else b

    def get(self, step: int, micro: int) -> Batch:
        key, future = self.queue.popleft()
        if key != (step, micro):
            raise RuntimeError(f"prefetched batch {key} but asked for {(step, micro)}")
        self._submit()
        return future.result()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class ValBatches:
    """Consecutive validation windows; batch `i` across all ranks covers rows `[i * world * micro_batch, ...)`."""

    def __init__(self, data_dir: Path, seq_len: int, micro_batch: int, rank: int, world: int):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        meta = load_meta(data_dir)
        self.tokens = TokenShards([Path(data_dir) / f for f in meta["val"]])
        self.seq_len, self.micro_batch, self.rank, self.world = seq_len, micro_batch, rank, world
        self.n_rows = (len(self.tokens) - 1) // seq_len
        if self.n_rows < 1:
            raise ValueError(f"{data_dir} holds fewer than seq_len + 1 validation tokens")

    def n_batches(self, tokens: int) -> int:
        per_batch = self.world * self.micro_batch * self.seq_len
        return max(1, min(tokens // per_batch, self.n_rows // (self.world * self.micro_batch)))

    def get(self, i: int) -> Batch:
        first = (i * self.world + self.rank) * self.micro_batch
        rows = [
            self.tokens.read(((first + j) % self.n_rows) * self.seq_len, self.seq_len + 1)
            for j in range(self.micro_batch)
        ]
        return _batch(rows)
