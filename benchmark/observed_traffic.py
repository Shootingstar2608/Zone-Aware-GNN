"""Lazy METR-LA windows: observed targets, purged splits, train-only scaling."""
from __future__ import annotations
import numpy as np


def purged_splits(samples: int, t_in: int, t_out: int) -> dict:
    train, val, gap = int(samples*.7), int(samples*.1), t_in+t_out-1
    val_start, test_start = train+gap, train+gap+val+gap
    if not train or not val or test_start >= samples:
        raise ValueError("Insufficient history for purged train/validation/test")
    return {"train": list(range(train)), "validation": list(range(val_start, val_start+val)),
            "test": list(range(test_start, samples))}


class ObservedTrafficWindows:
    """A Dataset-compatible consumer; no materialized full window cube.

    Raw arrays have shape (time,node,2): speed and day fraction. Y stays in
    source speed units; zero/non-finite targets are unavailable by policy.
    Consumers must select Y_valid before loss, including before multiplying.
    """
    def __init__(self, values, indices, *, mean: float, std: float, t_in=12, t_out=12):
        if values.ndim != 3 or values.shape[2] != 2 or t_in < 1 or t_out < 1:
            raise ValueError("Expected (time,node,2) and positive window sizes")
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("Invalid train scaler")
        self.values, self.indices = values, np.asarray(indices, dtype=np.int64)
        self.mean, self.std, self.t_in, self.t_out = float(mean), float(std), t_in, t_out
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max()+t_in+t_out > len(values)):
            raise ValueError("Window index out of range")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start = int(self.indices[index])
        history = np.array(self.values[start:start+self.t_in], dtype=np.float32)
        future = np.array(self.values[start+self.t_in:start+self.t_in+self.t_out, :, 0], dtype=np.float32).T
        valid_x = np.isfinite(history[:, :, 0]) & (history[:, :, 0] > 0)
        valid_y = np.isfinite(future) & (future > 0)
        X = np.zeros((history.shape[1], self.t_in, 3), dtype=np.float32)
        X[:, :, 0] = np.where(valid_x, (history[:, :, 0]-self.mean)/self.std, 0.).T
        X[:, :, 1] = history[:, :, 1].T
        X[:, :, 2] = valid_x.T
        return {"X": X, "Y": np.where(valid_y, future, np.nan), "Y_valid": valid_y,
                "start_index": start}
