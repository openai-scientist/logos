"""Level text and the order candidates between numeric columns of one group."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from logos_data.harmonise import numbers_of


def level_text(value: object) -> str:
    """A level as text, with a whole number in its short form: a file read as floats holds 1.0
    where the dictionary lists 1, and the two are one level."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def order_candidates(
    frame: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    min_cell: int,
    max_share: float,
    min_levels: int,
) -> list[dict[str, Any]]:
    """Pairs of numeric columns of one group (columns that share a unit) that are almost always in
    one order. Over the rows where both are present (at least ``min_cell``), the rarer order is
    present but at most ``max_share`` of them. ``lo`` is the column that is usually the smaller;
    ``violations`` counts the rows where it exceeds ``hi``. A column with ``min_levels`` or fewer
    distinct values (a rating scale, a small count) is left out. Counts only."""
    numbers: dict[str, pd.Series] = {}
    found: list[dict[str, Any]] = []
    for columns in groups.values():
        for c in columns:
            if c not in numbers:
                numbers[c] = numbers_of(frame[c])
        wide = [c for c in columns if numbers[c].nunique() > min_levels]
        for i, a in enumerate(wide):
            for b in wide[i + 1 :]:
                both = numbers[a].notna() & numbers[b].notna()
                n = int(both.sum())
                if n < min_cell:
                    continue
                above = int((numbers[a][both] > numbers[b][both]).sum())
                below = int((numbers[a][both] < numbers[b][both]).sum())
                rarer = min(above, below)
                if rarer == 0 or rarer / n > max_share:
                    continue
                lo, hi = (a, b) if above < below else (b, a)
                found.append({"lo": lo, "hi": hi, "rows": n, "violations": rarer})
    return found
