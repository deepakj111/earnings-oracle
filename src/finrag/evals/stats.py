"""Bootstrap confidence intervals for per-question scores."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SEED = 20261128


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(SEED)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean of (b - a) over the same questions, with a percentile interval.

    Pairing removes question difficulty from the comparison, so it detects
    smaller real differences than comparing two independent intervals.
    """
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    lo, hi = bootstrap_ci(d.tolist(), n_resamples, alpha)
    return (float(d.mean()), lo, hi)
