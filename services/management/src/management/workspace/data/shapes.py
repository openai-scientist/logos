"""How the outcome changes along one column, as groups of rows: what a picture of a relation needs
and never a row. A number column is cut in bands of equal width, a text column in its levels; each
group gives its count and the outcome's middle half (or the share of one level). A group of fewer
than ``FEWEST`` rows is joined to its neighbour, or left out when it is a level."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

#: the fewest rows of a group that is shown: the middle half of fewer is nearly their own values
FEWEST = 10
#: about how many bands a number column is cut in
BANDS = 10
MOST_LEVELS = 8


def _round(value: float) -> float:
    return float(f"{value:.4g}") if abs(value) < 1000 else round(float(value), 1)


def _step(span: float, whole: bool) -> float:
    """The smallest step a reader counts in (1, 2, 2.5 or 5 by a power of ten) that cuts ``span``
    in at most ``BANDS`` bands."""
    wanted = span / BANDS
    power = 10.0 ** np.floor(np.log10(wanted))
    steps = [m * power for m in (1, 2, 2.5, 5, 10)]
    if whole:
        steps = [s for s in steps if float(s).is_integer()] or [1.0]
    return next(s for s in steps if s >= wanted * (1 - 1e-9))


def _joined(cuts: list[np.ndarray], fewest: int) -> list[tuple[int, int]]:
    """The bands as (first, last) positions, each with ``fewest`` rows or more: a band too small is
    joined to the smaller of its neighbours."""
    bands = [(i, i, len(c)) for i, c in enumerate(cuts)]
    while len(bands) > 1:
        i = min(range(len(bands)), key=lambda k: bands[k][2])
        if bands[i][2] >= fewest:
            break
        beside = [k for k in (i - 1, i + 1) if 0 <= k < len(bands)]
        j = min(beside, key=lambda k: bands[k][2])
        a, b = sorted((i, j))
        bands[a : b + 1] = [(bands[a][0], bands[b][1], bands[a][2] + bands[b][2])]
    return [(a, b) for a, b, n in bands if n >= fewest]


def _number_groups(x: np.ndarray, fewest: int) -> list[dict[str, Any]]:
    """The bands of a number column: where each starts and ends (null at an open end) and the
    positions of its rows."""
    whole = bool((x == np.round(x)).all())
    values = np.unique(x)
    if whole and len(values) <= BANDS:
        cuts = [np.flatnonzero(x == v) for v in values]
        return [
            {
                "from": float(values[a]),
                "to": float(values[b]),
                "rows": np.concatenate(cuts[a : b + 1]),
            }
            for a, b in _joined(cuts, fewest)
        ]
    low, high = np.quantile(x, [0.02, 0.98])
    if high <= low:
        return []
    step = _step(high - low, whole)
    first, last = np.floor(low / step), np.ceil(high / step)
    edges = np.round(np.arange(first, last + 1) * step, 10)
    # the ends are open: a value far from the rest neither stretches the picture nor is named by it
    place = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    cuts = [np.flatnonzero(place == i) for i in range(len(edges) - 1)]
    bands = _joined(cuts, fewest)
    return [
        {
            "from": None if a == 0 else float(edges[a]),
            "to": None if b == len(cuts) - 1 else float(edges[b + 1]),
            "rows": np.concatenate(cuts[a : b + 1]),
        }
        for a, b in bands
    ]


def shape(cells: pd.Series, target: pd.Series, *, numeric: bool, level: Any = None,
          fewest: int = FEWEST) -> dict[str, Any] | None:  # fmt: skip
    """The groups of one column. ``target``: the outcome of the same rows, as numbers, or as
    classes when ``level`` names the one whose share is given. None with fewer than two groups."""
    filled = cells.notna() & target.notna()
    cells, target = cells[filled], target[filled]
    if len(cells) < 2 * fewest:
        return None
    left_out = 0
    if numeric:
        x = pd.to_numeric(cells, errors="coerce").to_numpy(dtype=float)
        found = [{**g, "at": _round(np.median(x[g["rows"]]))} for g in _number_groups(x, fewest)]
    else:
        text = cells.astype("string").str.strip()
        counts = text.value_counts()
        kept = [str(v) for v in counts[counts >= fewest].index[:MOST_LEVELS]]
        found = [
            {"label": v, "rows": np.flatnonzero((text == v).to_numpy(dtype=bool))} for v in kept
        ]
        left_out = int(len(text) - counts[kept].sum())
    if len(found) < 2:
        return None
    groups = []
    for g in found:
        rows = g.pop("rows")
        y = target.iloc[rows]
        if level is None:
            low, middle, high = np.quantile(y.to_numpy(dtype=float), [0.25, 0.5, 0.75])
            read = {"low": _round(low), "middle": _round(middle), "high": _round(high)}
        else:
            read = {"middle": round(float((y.astype("string") == str(level)).mean()), 3)}
        groups.append({**g, "n": len(rows), **read})
    return {"kind": "number" if numeric else "level", "groups": groups, "left_out": left_out}


def level_shown(target: pd.Series, positive: Any) -> str | None:
    """The level of a class outcome whose share is drawn: the one declared of interest, else the
    rarer of two. None when there are more and none was declared."""
    counts = target.dropna().astype("string").value_counts()
    if positive is not None and str(positive) in counts.index:
        return str(positive)
    return str(counts.index[-1]) if len(counts) == 2 else None
