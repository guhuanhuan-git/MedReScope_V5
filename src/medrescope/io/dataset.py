"""In-memory datasets and loaders.

Arrays are ``(n, channels, time)`` in mV, matching the convolution convention so
no call site has to transpose. Labels are the PTB-XL superclass targets, one
binary column per superclass; a task selects a column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Arrays:
    x: np.ndarray            # (n, C, T) mV
    y: np.ndarray | None = None   # (n,) or (n, n_classes)
    record_ids: np.ndarray | None = None
    patient_ids: np.ndarray | None = None
    channel_names: Sequence[str] | None = None
    weights: np.ndarray | None = None   # (n, T) per-sample weights for morph_weighted

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=np.float32)
        if self.x.ndim != 3:
            raise ValueError("x must be (n, channels, time)")
        if not np.isfinite(self.x).all():
            raise ValueError("x contains NaN/Inf: fix the preprocessing, never impute")
        if self.y is not None:
            self.y = np.asarray(self.y)
            if self.y.shape[0] != self.x.shape[0]:
                raise ValueError("x and y disagree on the number of records")
        if self.channel_names is not None and len(self.channel_names) != self.x.shape[1]:
            raise ValueError("channel_names does not match the channel axis")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def subset(self, idx: Sequence[int]) -> "Arrays":
        idx = np.asarray(idx, dtype=int)
        return Arrays(
            x=self.x[idx],
            y=None if self.y is None else self.y[idx],
            record_ids=None if self.record_ids is None else np.asarray(self.record_ids)[idx],
            patient_ids=None if self.patient_ids is None else np.asarray(self.patient_ids)[idx],
            channel_names=self.channel_names,
            weights=None if self.weights is None else np.asarray(self.weights)[idx],
        )

    def channel(self, name: str) -> np.ndarray:
        if self.channel_names is None:
            raise ValueError("channel_names is not set")
        return self.x[:, list(self.channel_names).index(name)]


class TorchDataset:
    """Thin torch adapter; returns dicts so batches carry their record ids."""

    def __init__(self, arrays: Arrays, task_col: int | None = None, transform=None):
        self.arrays = arrays
        self.task_col = task_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, i: int):
        import torch

        x = self.arrays.x[i]
        if self.transform is not None:
            x = self.transform(x)
        item = {"x": torch.from_numpy(np.ascontiguousarray(x))}
        if self.arrays.y is not None:
            y = self.arrays.y[i]
            if self.task_col is not None and np.ndim(y) > 0:
                y = y[self.task_col]
            if np.ndim(y) > 0:
                raise ValueError(
                    "batch label is still a vector: pass task_col so a single binary "
                    "target is selected (e.g. the MI column for the auxiliary term)"
                )
            item["y"] = torch.tensor(float(y), dtype=torch.float32)
        item["idx"] = torch.tensor(i, dtype=torch.long)
        return item


def make_loader(arrays: Arrays, batch_size: int, shuffle: bool, seed: int = 0,
                task_col: int | None = None, workers: int = 0, transform=None):
    from torch.utils.data import DataLoader

    from ..train.engine import loader_generator

    g, init = loader_generator(seed)
    return DataLoader(
        TorchDataset(arrays, task_col=task_col, transform=transform),
        batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
        worker_init_fn=init if workers else None, num_workers=workers, drop_last=False,
    )


def generator_lead_index(arrays: Arrays) -> tuple[int, np.ndarray]:
    """Generator task: Lead I in, the seven other leads out."""
    if arrays.channel_names is None:
        raise ValueError("Arrays needs channel_names to know which lead is the input")
    names = list(arrays.channel_names)
    i_in = names.index("I")
    out = np.asarray([k for k in range(len(names)) if k != i_in], dtype=int)
    return i_in, out
