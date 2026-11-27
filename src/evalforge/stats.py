"""Bootstrap statistics for small eval sets, where a single mean score hides a lot of noise."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap: returns (mean, low, high) for a (1 - alpha) interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def paired_bootstrap_delta(
    base: Sequence[float], new: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """CI on mean(new - base) over the same cases; resampling pairs keeps per-case difficulty fixed."""
    if len(base) != len(new):
        raise ValueError("paired samples must have equal length")
    return bootstrap_ci(np.asarray(new, float) - np.asarray(base, float), n_resamples, alpha, seed)


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0
