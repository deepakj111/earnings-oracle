"""Bootstrap confidence intervals and paired tests for per-question scores."""

from __future__ import annotations

import math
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


def mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs.

    `wins` are questions only the second system gets right, `losses` those only
    the first does. Under no difference each discordant pair is a fair coin.
    """
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n)
    return min(1.0, 2 * tail)
