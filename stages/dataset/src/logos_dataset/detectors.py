"""The indices of careless responding, written here since the package that holds them
(``careless``) is R: the longest run of one answer (longstring), the intra-individual response
variability (IRV, the standard deviation of one person's answers) and the Mahalanobis distance
of a response pattern, after Curran 2016 and Dunn et al. 2018. They read a block of questions
answered on one scale (at least ``item_block_min`` columns of whole numbers with the same few
levels).

``careless`` returns the row positions it flags with what it computed; the suite turns them into
findings with counts only. It reads no outcome."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.params import Params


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


def item_block(frame: pd.DataFrame, numeric: list[str], *, p: Params | None = None) -> list[str]:
    """The largest set of at least ``item_block_min`` columns of whole numbers that share one scale
    of ``item_min_levels`` to ``item_max_levels`` levels (the same lowest and highest answer), in
    the table's order."""
    p = p or Params()
    scales: dict[tuple[float, float], list[str]] = {}
    for name in numeric:
        values = frame[name].dropna().astype(float)
        if values.empty or not (values == np.round(values)).all():
            continue
        low, high = float(values.min()), float(values.max())
        if p.item_min_levels <= high - low + 1 <= p.item_max_levels:
            scales.setdefault((low, high), []).append(name)
    best = max(scales.values(), key=len, default=[])
    if len(best) < p.item_block_min:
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


def response_variability(values: np.ndarray) -> np.ndarray:
    """The standard deviation of each row's answers (Dunn et al. 2018)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanstd(values, axis=1)


def runs_by_chance(block: np.ndarray, cut: int) -> float:
    """How many rows of ``block`` would hold ``cut`` equal answers in a row if each answer were
    drawn alone, by the shares of its own question. People answer alike questions alike, so honest
    rows with such a run are more than this, not fewer."""
    levels = np.unique(block[~np.isnan(block)])
    # the chance of each last answer (row) and length of its run (column), none yet of ``cut``
    held = np.zeros((len(levels), cut - 1))
    for j, answers in enumerate(block.T):
        given = answers[~np.isnan(answers)]
        share = np.array([(given == level).sum() for level in levels]) / max(len(given), 1)
        first = share if j == 0 else (held.sum() - held.sum(axis=1)) * share
        held = np.column_stack([first, held[:, :-1] * share[:, None]])
    return float(len(block) * (1 - held.sum())) if len(levels) else 0.0


def careless(
    frame: pd.DataFrame,
    items: list[str],
    *,
    longstring_share: float = 0.8,
    irv_max: float = 0.35,
    alpha: float = 0.001,
    p: Params | None = None,
) -> dict[str, Flagged]:
    """The three indices on the block ``items``: rows whose longstring reaches ``longstring_share``
    of the items, rows whose IRV is at most ``irv_max`` (one answer for nearly every question),
    and rows whose Mahalanobis distance passes the chi-square quantile 1 - alpha (a pattern unlike
    the others', as random answers give)."""
    p = p or Params()
    values = frame[items].to_numpy(dtype=float)
    answered = np.flatnonzero((~np.isnan(values)).sum(axis=1) >= p.item_block_min)
    block = values[answered]
    run_cut = max(p.item_block_min, math.ceil(longstring_share * len(items)))
    runs = longstring(block)
    spread = response_variability(block)
    complete, rows = _complete(frame, items)
    distance_rows = np.array([], dtype=int)
    cut = float(stats.chi2.ppf(1 - alpha, len(items)))
    if len(complete) > len(items) + p.covariance_extra_rows:
        centred = complete - complete.mean(axis=0)
        inverse = np.linalg.pinv(np.cov(complete, rowvar=False))
        distance = np.einsum("ij,jk,ik->i", centred, inverse, centred)
        distance_rows = rows[distance > cut]
    chance = {"cutoff": run_cut, "expected_by_chance": round(runs_by_chance(block, run_cut), 1)}
    return {
        "longstring": Flagged(answered[runs >= run_cut], len(block), items, chance),
        "irv": Flagged(answered[spread <= irv_max], len(block), items, {"cutoff": irv_max}),
        "mahalanobis": Flagged(distance_rows, len(complete), items, {"cutoff": round(cut, 6)}),
    }
