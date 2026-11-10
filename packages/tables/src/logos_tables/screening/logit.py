"""A logistic regression by iteratively reweighted least squares, and the coding of its columns.

Used only to describe a table: how well other columns tell which rows are missing, or which rows
received an exposure. A fit that separates the classes keeps the fitted chances near 0 and 1 after
the last iteration, which is the answer those two questions want."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

_ITERATIONS = 25
_TOLERANCE = 1e-8
_ETA_LIMIT = 30.0  # a linear predictor beyond this is a fitted chance of 0 or 1 for any table


def fit(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """The fitted chance of each row and the log-likelihood of ``y`` (0 and 1) on ``design`` (no
    intercept column; one is added)."""
    x = np.column_stack([np.ones(len(y)), design])
    beta = np.zeros(x.shape[1])
    beta[0] = float(np.log(y.mean() / (1 - y.mean())))
    for _ in range(_ITERATIONS):
        eta = np.clip(x @ beta, -_ETA_LIMIT, _ETA_LIMIT)
        chance = expit(eta)
        weight = np.clip(chance * (1 - chance), 1e-10, None)
        root = np.sqrt(weight)
        target = eta + (y - chance) / weight
        new, *_ = np.linalg.lstsq(x * root[:, None], root * target, rcond=None)
        done = float(np.abs(new - beta).max()) < _TOLERANCE
        beta = new
        if done:
            break
    chance = expit(np.clip(x @ beta, -_ETA_LIMIT, _ETA_LIMIT))
    return chance, log_likelihood(y, chance)


def log_likelihood(y: np.ndarray, chance: np.ndarray) -> float:
    held = np.clip(chance, 1e-300, 1 - 1e-16)
    return float((y * np.log(held) + (1 - y) * np.log1p(-held)).sum())


def auc(y: np.ndarray, chance: np.ndarray) -> float:
    """The share of (1, 0) pairs of rows in which the row with 1 has the larger fitted chance."""
    ones = int(y.sum())
    zeros = len(y) - ones
    return float((rankdata(chance)[y == 1].sum() - ones * (ones + 1) / 2) / (ones * zeros))


def coded(series: pd.Series, numeric: bool, min_cell: int, max_levels: int) -> pd.DataFrame | None:
    """The columns of ``series`` in a design: a number as itself, a category as the indicators of
    every level but the first, among the levels of at least ``min_cell`` rows; a row of a rarer
    level is missing. None when the column has nothing to give."""
    if numeric:
        return None if series.nunique() < 2 else series.astype(float).to_frame()
    cells = series.astype(str).where(series.notna())
    counts = cells.value_counts()
    kept = sorted(str(level) for level, n in counts.items() if n >= min_cell)
    if not 2 <= len(kept) <= max_levels:
        return None
    cells = cells.where(cells.isin(kept))
    dummies = pd.get_dummies(cells, dtype=float)[kept[1:]]
    return dummies.where(cells.notna())
