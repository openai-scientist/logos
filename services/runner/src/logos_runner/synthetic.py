"""A synthetic table made from the data card alone.

Each variable is drawn on its own from what the card records about it, so the table keeps no
relation between variables. It has the cell form ``read_table`` gives a CSV: every cell is text
and an empty cell is the empty string. It lets a spec run before any real row is read."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataCard, Variable
from logos_tables.masks import number_text

_MERGED = re.compile(r"^<(\d+) levels below min_cell>$")
_QUANTILE_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]


def synthesize(card: DataCard, seed: int) -> pd.DataFrame:
    """``card.n_rows`` rows with one text column per card variable, in ``position`` order."""
    weight = card.design.weight if card.design else None
    columns = {}
    for variable in sorted(card.variables, key=lambda v: v.position):
        rng = np.random.default_rng([seed, variable.position])
        columns[variable.name] = _column(variable, card, rng, variable.name == weight)
    return pd.DataFrame(columns, index=pd.RangeIndex(card.n_rows), dtype=object)


def _column(variable: Variable, card: DataCard, rng, is_weight: bool) -> list[str]:
    n = card.n_rows
    if variable.type == "date" or variable.kind in ("free_text", "identifier"):
        return [f"x{i}" for i in range(n)]
    summary = variable.summary
    if is_weight and not _has_scale_summary(variable):
        return ["1"] * n
    scale = variable.measure == "scale"
    coded = [
        (entry.value, entry.count)
        for entry in variable.values
        if entry.missing and entry.count is not None
    ]
    listed = {value for value, _ in coded}
    if scale:
        coded += [(code, 1) for code in variable.missing_values if code not in listed]
    n_coded = sum(count for _, count in coded)
    n_empty = max(0, summary.n_missing - sum(c for v, c in coded if v in listed))
    n_empty = min(n_empty, n)
    if n_coded + n_empty > n:  # a card that disagrees with its row count: keep the empties first
        n_coded = max(0, n - n_empty)
        coded = _trim(coded, n_coded)
    n_valid = n - n_empty - sum(count for _, count in coded)
    draws = _numbers(variable, n_valid, rng) if scale else _levels(variable, card, n_valid, rng)
    cells = [*draws, *[""] * n_empty]
    for value, count in coded:
        cells.extend([value] * count)
    order = rng.permutation(len(cells))
    return [cells[i] for i in order]


def _trim(coded: list[tuple[str, int]], limit: int) -> list[tuple[str, int]]:
    kept = []
    for value, count in coded:
        take = min(count, limit)
        if take:
            kept.append((value, take))
        limit -= take
    return kept


def _has_scale_summary(variable: Variable) -> bool:
    s = variable.summary
    return _quantiles(variable) is not None or (s.mean is not None and s.sd is not None)


def _quantiles(variable: Variable) -> list[float] | None:
    s = variable.summary
    points = [s.min, s.p25, s.median, s.p75, s.max]
    return None if any(p is None for p in points) else [float(p) for p in points]


def _numbers(variable: Variable, count: int, rng) -> list[str]:
    s = variable.summary
    points = _quantiles(variable)
    if points is not None:
        draws = np.interp(rng.random(count), _QUANTILE_LEVELS, points)
        if all(float(p).is_integer() for p in points):
            draws = np.round(draws)
    elif s.mean is not None and s.sd is not None:
        draws = rng.normal(s.mean, s.sd, count)
    else:
        draws = rng.normal(0.0, 1.0, count)
    return [number_text(float(v)) for v in draws]


def _levels(variable: Variable, card: DataCard, count: int, rng) -> list[str]:
    texts: list[str] = []
    weights: list[float] = []
    floor = card.min_cell / 2
    for entry in variable.values:
        if entry.missing:
            continue
        share = float(entry.count) if entry.count is not None else floor
        merged = _MERGED.match(entry.value)
        if merged:
            k = int(merged.group(1))
            texts.extend(f"rare_{i}" for i in range(1, k + 1))
            weights.extend([share / k] * k)
        else:
            texts.append(entry.value)
            weights.append(share)
    if not texts:
        distinct = max(1, variable.summary.n_distinct or 1)
        texts = [f"v{i}" for i in range(1, distinct + 1)]
        weights = [1.0] * distinct
    if count <= 0:
        return []
    probabilities = np.asarray(weights) / sum(weights)
    return [texts[i] for i in rng.choice(len(texts), size=count, p=probabilities)]
