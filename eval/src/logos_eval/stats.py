"""Mean and bootstrap confidence interval."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int


def mean_ci(
    values: Sequence[float | None], *, resamples: int = 2000, seed: int = 0
) -> Interval | None:
    """Mean with a percentile bootstrap 95% interval; None values are left out.

    One value gives a zero-width interval. No value gives None."""
    data = [v for v in values if v is not None]
    if not data:
        return None
    mean = sum(data) / len(data)
    if len(data) == 1:
        return Interval(mean, mean, mean, 1)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(data, k=len(data))) / len(data) for _ in range(resamples))
    low = means[int(0.025 * (resamples - 1))]
    high = means[int(0.975 * (resamples - 1))]
    return Interval(mean, low, high, len(data))
