"""How the rows of a table depend on each other and on their place: columns that repeat within a
unit, columns that change along the file or along a date, and columns that other columns
reproduce."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logos_data.collinearity import factors
from logos_data.screening.model import (
    DECIMALS,
    NOT_READ,
    TOO_FEW_ROWS,
    Clear,
    Found,
    Hit,
    Skip,
    Table,
)
from logos_data.unit_icc import intraclass

_ATTRIBUTE_OF_UNIT = 1 - 1e-9  # a share this high means the column is one value per unit
_TOO_FEW_UNITS = "too_few_units"  # a column of fewer units than the check reads
_TOO_FEW_ROWS_PER_UNIT = "too_few_rows_per_unit"  # fewer than two rows a unit: no ICC to read


def _rounded(value: float) -> float:
    return round(float(value), DECIMALS)


def _numbered(codes: np.ndarray) -> tuple[np.ndarray, int]:
    """``codes`` numbered from 0 without a gap, and how many there are."""
    held = np.bincount(codes, minlength=1) > 0
    return (np.cumsum(held) - 1)[codes], int(held.sum())


def _icc_of(values: np.ndarray, codes: np.ndarray) -> float | None:
    """The intraclass correlation of ``values`` over the rows with a value and a group."""
    keep = (codes >= 0) & ~np.isnan(values)
    kept, present = _numbered(codes[keep])
    if present < 2 or len(kept) <= present:
        return None
    return intraclass([values[keep]], kept, present)


def cluster_icc(table: Table) -> list[Found]:
    """Each column of ``groupings``, which someone stated groups rows, with at least
    ``cluster_min_units`` units and two rows per unit on average: how alike the rows of a unit are
    on the measured columns, the most alike first, by the intraclass correlation. The largest is
    given with its design effect, ``1 + (m - 1) * icc`` for the ``m`` rows of the unit of a
    typical row: a small correlation in large units still costs most of the rows. A column with
    one value per unit describes the unit and is not counted. The check reads the numeric columns:
    it names the outcomes and the categorical columns it did not read. A group whose rows are no
    more alike than any others is a ``Clear``, and one it cannot read a skip with its reason."""
    a = table.args
    frame = table.frame
    found: list[Found] = []
    for group in dict.fromkeys(a.groupings):
        cells = frame[group].astype(str).where(frame[group].notna())
        rows = int(cells.notna().sum())
        units = int(cells.nunique())
        if units < a.cluster_min_units:
            found.append(Skip([group], _TOO_FEW_UNITS))
            continue
        if rows < 2 * units:
            found.append(Skip([group], _TOO_FEW_ROWS_PER_UNIT))
            continue
        measured = [c for c in table.numeric if c != group]
        unread = [c for c in [*a.outcomes, *table.categorical] if c not in (group, *measured)]
        if unread:
            found.append(Skip([group, *unread], NOT_READ))
        codes, _ = pd.factorize(cells)
        shares = [(_icc_of(frame[c].to_numpy(dtype=float), codes), c) for c in measured]
        ranked = sorted(
            ((s, c) for s, c in shares if s is not None and s < _ATTRIBUTE_OF_UNIT), reverse=True
        )
        if not ranked:
            found.append(Skip([group], NOT_READ))
            continue
        largest = ranked[0][0]
        held = float((np.bincount(codes[codes >= 0]) ** 2).sum()) / rows
        counts = {"n_units": units, "n_rows": rows}
        statistic = {
            "name": "icc",
            "value": _rounded(largest),
            "design_effect": _rounded(1 + (held - 1) * largest),
        }
        alike = [c for share, c in ranked if share > 0]
        found.append(
            Hit([group, *alike], counts, statistic) if alike else Clear([group], counts, statistic)
        )
    return found


def linear_combination(table: Table) -> list[Found]:
    """The numeric columns the others reproduce: a variance inflation factor of at least
    ``linear_vif`` over the rows complete in the columns with at most ``linear_max_missing`` of
    their cells missing, the first ``max_columns`` of them. A column that varies and is left out by
    either limit is named as not read."""
    a = table.args
    frame = table.frame
    usable = [
        c
        for c in table.numeric
        if frame[c].nunique() >= 2 and frame[c].isna().mean() <= a.linear_max_missing
    ][: a.max_columns]
    left = [c for c in table.numeric if c not in usable and frame[c].nunique() >= 2]
    unread: list[Found] = [Skip(left, NOT_READ)] if left else []
    if len(usable) < 2:
        return unread
    complete = frame[usable].dropna()
    if len(complete) < max(a.min_cell, len(usable) + 2):
        return [Skip(usable, TOO_FEW_ROWS), *unread]
    values = factors(complete.to_numpy(dtype=float))
    above = [(v, c) for v, c in zip(values, usable, strict=True) if v >= a.linear_vif]
    if not above:
        return unread
    statistic = {"name": "vif", "value": _rounded(max(v for v, _ in above))}
    return [Hit([c for _, c in above], {"n_rows": len(complete)}, statistic), *unread]
