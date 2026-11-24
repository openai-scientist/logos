"""The smallest effect a fixed sample can detect, shared by the stages that plan a test.

``correlation_mde`` solves the smallest |r| a test of zero correlation detects with the target
power, by the Fisher z approximation: the z transform of r has standard error 1 / sqrt(n - 3), so
the detectable z is the sum of the critical normal value and the power quantile over that error,
and tanh takes it back to r. It assesses nothing about the plan.
"""

from __future__ import annotations

import math


def correlation_mde(n: int, alpha: float, power: float, two_sided: bool = True) -> float | None:
    """The smallest |r| detected with ``power`` at level ``alpha`` from ``n`` rows; ``None`` when
    the target power does not exceed the level, so no effect is the smallest."""
    from scipy.stats import norm  # lazy: scipy dominates import time

    if n < 4:
        raise ValueError("a correlation test needs at least 4 rows")
    z = float(norm.isf(alpha / (2 if two_sided else 1)) + norm.ppf(power))
    if z <= 0:
        return None
    return math.tanh(z / math.sqrt(n - 3))
