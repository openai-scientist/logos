"""Columns that name a unit of observation, found from the data and not from the column name."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

_MIN_SUPPORT = 2  # other columns that must stay constant within every unit
_SAMPLE_UNITS = 2000  # repeated units tested for that constancy


def _constant_within(codes: np.ndarray, rows: np.ndarray, other: pd.Series) -> bool:
    """True when ``other`` has one value within every unit of ``rows`` and at least two values
    across them. A missing cell takes no part."""
    values = pd.factorize(other.iloc[rows])[0]
    present = values >= 0
    if len(np.unique(values[present])) < 2:
        return False
    within = pd.Series(values[present]).groupby(codes[rows][present]).nunique()
    return bool((within <= 1).all())


def unit_candidates(frame: pd.DataFrame, identifiers: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The columns whose values repeat on average at least twice and that behave as a unit: at
    least ``_MIN_SUPPORT`` other columns hold one value within every unit and differ between
    units, as a person's sex and birth year do across the person's rows. A column such as
    ``gender`` repeats too, but no other column is constant within its values. Each entry has the
    ``column``, its number of units (``n_units``) and its valid rows (``n_rows``). A column made of
    the repeats of a finer column (an age group beside an age) cannot be told from a unit, so the
    researcher may see it listed. Only the first ``_SAMPLE_UNITS`` repeated units are tested."""
    skip = set(identifiers)
    found: list[dict[str, Any]] = []
    for name in frame.columns:
        if name in skip:
            continue
        codes, _ = pd.factorize(frame[name])
        valid = codes >= 0
        n_valid = int(valid.sum())
        sizes = np.bincount(codes[valid]) if n_valid else np.zeros(0, dtype=np.int64)
        n_units = len(sizes)
        if n_units < 2 or n_units * 2 > n_valid:
            continue
        rows = np.flatnonzero(valid)
        rows = rows[sizes[codes[rows]] >= 2]
        repeated = np.unique(codes[rows])[:_SAMPLE_UNITS]
        rows = rows[np.isin(codes[rows], repeated)]
        support = 0
        for other in frame.columns:
            if other == name:
                continue
            if _constant_within(codes, rows, frame[other]):
                support += 1
                if support == _MIN_SUPPORT:
                    break
        if support >= _MIN_SUPPORT:
            found.append({"column": str(name), "n_units": n_units, "n_rows": n_valid})
    return found
