"""Detectors wrapped from libraries, not rewritten: the minimum covariance determinant
(``sklearn.covariance.MinCovDet``) and the isolation forest (``sklearn.ensemble``) for rows far
from the rest, and PELT (``ruptures``, BSD-2) for change points along the row order.

The indices of careless responding are written here, since the package that holds them
(``careless``) is R: the longest run of one answer (longstring), the intra-individual response
variability (IRV, the standard deviation of one person's answers) and the Mahalanobis distance
of a response pattern, after Curran 2016 and Dunn et al. 2018. They read a block of questions
answered on one scale (at least ``ITEM_BLOCK_MIN`` columns of whole numbers with the same few
levels).

Each function returns the row positions it flags with what it computed; the suite turns them into
findings with counts only. None reads the outcome."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.params import Params

#: The sizes these detectors read are fields of ``Params``; the names stay for their readers.
_P = Params()
ITEM_BLOCK_MIN = _P.item_block_min
ITEM_LEVELS = (_P.item_min_levels, _P.item_max_levels)


class NotApplicable(ValueError):
    """The table holds nothing this detector reads; the message is the reason code."""


@dataclass
class Flagged:
    positions: np.ndarray
    used_rows: int
    columns: list[str]
    statistics: dict = field(default_factory=dict)


def _complete(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    values = frame[columns].to_numpy(dtype=float)
    keep = ~np.isnan(values).any(axis=1)
    return values[keep], np.flatnonzero(keep)


def outlier_columns(frame: pd.DataFrame, numeric: list[str], max_columns: int = 20) -> list[str]:
    """The numeric columns a multivariate detector reads: at least ``outlier_min_distinct``
    distinct values and a spread, the ones with the most distinct values first."""
    distinct = {c: frame[c].nunique() for c in numeric}
    least = _P.outlier_min_distinct
    kept = [c for c in numeric if distinct[c] >= least and frame[c].std(skipna=True) > 0]
    return sorted(kept, key=lambda c: -distinct[c])[:max_columns]


def mcd_outliers(
    frame: pd.DataFrame, columns: list[str], *, seed: int, alpha: float = 0.001
) -> Flagged:
    """Rows whose robust squared Mahalanobis distance passes the chi-square quantile 1 - alpha."""
    from sklearn.covariance import MinCovDet

    if len(columns) < 2:
        raise NotApplicable("too_few_columns")
    values, rows = _complete(frame, columns)
    if len(values) < _P.covariance_rows_per_column * len(columns) + _P.covariance_extra_rows:
        raise NotApplicable("too_few_rows")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MinCovDet(random_state=seed).fit(values)
    distance = model.mahalanobis(values)
    cut = float(stats.chi2.ppf(1 - alpha, len(columns)))
    return Flagged(rows[distance > cut], len(values), columns, {"cutoff": round(cut, 6)})


def isolation_outliers(
    frame: pd.DataFrame, columns: list[str], *, seed: int, score_max: float = -0.65
) -> Flagged:
    """Rows whose isolation forest score is below ``score_max`` (the forest's own scale, from -1,
    isolated at once, to 0)."""
    from sklearn.ensemble import IsolationForest

    if len(columns) < 2:
        raise NotApplicable("too_few_columns")
    values, rows = _complete(frame, columns)
    if len(values) < _P.isolation_min_rows:
        raise NotApplicable("too_few_rows")
    forest = IsolationForest(n_estimators=_P.isolation_trees, random_state=seed).fit(values)
    score = forest.score_samples(values)
    return Flagged(rows[score < score_max], len(values), columns, {"score_max": score_max})


def change_points(series: pd.Series, *, penalty_per_log_n: float = 3.0) -> list[int]:
    """The row positions where the mean of ``series`` changes along the row order (PELT on the
    series scaled by its noise, read from the differences of neighbours; the penalty is
    ``penalty_per_log_n`` times log n). Empty cells are left out of the order."""
    import ruptures

    filled = series.astype(float)
    positions = np.flatnonzero(filled.notna().to_numpy())
    x = filled.to_numpy()[positions]
    n = len(x)
    if n < _P.change_min_rows:
        raise NotApplicable("too_few_rows")
    noise = float(np.std(np.diff(x))) / math.sqrt(2)
    if noise == 0:
        raise NotApplicable("no_noise")
    scaled = ((x - np.median(x)) / noise).reshape(-1, 1)
    # candidate positions every step rows: about ``change_candidates`` of them
    step = max(_P.change_min_step, n // _P.change_candidates)
    algo = ruptures.Pelt(model="l2", min_size=max(_P.change_min_size, step), jump=step)
    breaks = algo.fit(scaled).predict(pen=penalty_per_log_n * math.log(n))[:-1]
    return [int(positions[b]) for b in breaks]


# ---- careless responding ------------------------------------------------------------------------


def item_block(frame: pd.DataFrame, numeric: list[str]) -> list[str]:
    """The largest set of at least ``ITEM_BLOCK_MIN`` columns of whole numbers that share one scale
    of ``ITEM_LEVELS`` levels (the same lowest and highest answer), in the table's order."""
    scales: dict[tuple[float, float], list[str]] = {}
    for name in numeric:
        values = frame[name].dropna().astype(float)
        if values.empty or not (values == np.round(values)).all():
            continue
        low, high = float(values.min()), float(values.max())
        if ITEM_LEVELS[0] <= high - low + 1 <= ITEM_LEVELS[1]:
            scales.setdefault((low, high), []).append(name)
    best = max(scales.values(), key=len, default=[])
    if len(best) < ITEM_BLOCK_MIN:
        raise NotApplicable("no_item_block")
    return best


def longstring(values: np.ndarray) -> np.ndarray:
    """The longest run of one answer in each row (a missing answer ends a run)."""
    out = np.zeros(len(values), dtype=int)
    for i, row in enumerate(values):
        best = run = 0
        previous = None
        for v in row:
            if np.isnan(v):
                run, previous = 0, None
                continue
            run = run + 1 if v == previous else 1
            previous = v
            best = max(best, run)
        out[i] = best
    return out


def irv(values: np.ndarray) -> np.ndarray:
    """The standard deviation of each row's answers (Dunn et al. 2018)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanstd(values, axis=1)


def careless(
    frame: pd.DataFrame,
    items: list[str],
    *,
    longstring_share: float = 0.8,
    irv_max: float = 0.35,
    alpha: float = 0.001,
) -> dict[str, Flagged]:
    """The three indices on the block ``items``: rows whose longstring reaches ``longstring_share``
    of the items, rows whose IRV is at most ``irv_max`` (one answer for nearly every question),
    and rows whose Mahalanobis distance passes the chi-square quantile 1 - alpha (a pattern unlike
    the others', as random answers give)."""
    values = frame[items].to_numpy(dtype=float)
    answered = np.flatnonzero((~np.isnan(values)).sum(axis=1) >= ITEM_BLOCK_MIN)
    block = values[answered]
    run_cut = max(ITEM_BLOCK_MIN, math.ceil(longstring_share * len(items)))
    runs = longstring(block)
    spread = irv(block)
    complete, rows = _complete(frame, items)
    distance_rows = np.array([], dtype=int)
    cut = float(stats.chi2.ppf(1 - alpha, len(items)))
    if len(complete) > len(items) + _P.covariance_extra_rows:
        centred = complete - complete.mean(axis=0)
        inverse = np.linalg.pinv(np.cov(complete, rowvar=False))
        distance = np.einsum("ij,jk,ik->i", centred, inverse, centred)
        distance_rows = rows[distance > cut]
    return {
        "longstring": Flagged(answered[runs >= run_cut], len(block), items, {"cutoff": run_cut}),
        "irv": Flagged(answered[spread <= irv_max], len(block), items, {"cutoff": irv_max}),
        "mahalanobis": Flagged(distance_rows, len(complete), items, {"cutoff": round(cut, 6)}),
    }
