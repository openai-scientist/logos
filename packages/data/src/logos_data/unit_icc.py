"""The intraclass correlation of columns grouped by unit (analysis of variance estimator)."""

from __future__ import annotations

import numpy as np


def _mean_squares(values: np.ndarray, codes: np.ndarray, units: int) -> tuple[float, float]:
    """The between-unit and within-unit mean squares of ``values`` grouped by ``codes``."""
    sizes = np.bincount(codes, minlength=units).astype(float)
    means = np.bincount(codes, weights=values, minlength=units) / sizes
    grand = float(values.mean())
    between = float((sizes * (means - grand) ** 2).sum())
    within = float(((values - means[codes]) ** 2).sum())
    return between / (units - 1), within / (len(values) - units)


def intraclass(columns: list[np.ndarray], codes: np.ndarray, units: int) -> float | None:
    """The intraclass correlation of the columns taken together (one column: its own), or None
    when none of them varies."""
    total = len(codes)
    sizes = np.bincount(codes, minlength=units).astype(float)
    adjusted = (total - float((sizes**2).sum()) / total) / (units - 1)
    between = within = 0.0
    for values in columns:
        b, w = _mean_squares(values, codes, units)
        between, within = between + b, within + w
    denominator = between + (adjusted - 1.0) * within
    if between + within == 0.0 or denominator <= 0.0:
        return None
    return min(1.0, max(0.0, (between - within) / denominator))
