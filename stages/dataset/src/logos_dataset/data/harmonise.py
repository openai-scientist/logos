"""Comparing a primary source with a validation source without joining them."""

from __future__ import annotations

import re
from collections.abc import Mapping

import pandas as pd

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', " ": " "})


def normalise_text(value: str) -> str:
    """Straight quotes, plain spaces, single spacing, no edge whitespace."""
    return re.sub(r"\s+", " ", value.translate(_QUOTES)).strip()


def same_name_pairs(primary: pd.DataFrame, validation: pd.DataFrame) -> list[str]:
    """Column names that both tables carry, in the order of the primary."""
    other = set(validation.columns)
    return [str(c) for c in primary.columns if c in other]


def _levels(series: pd.Series, value_map: Mapping[str, str] | None) -> set[str]:
    mapping = {normalise_text(k): normalise_text(v) for k, v in (value_map or {}).items()}
    levels: set[str] = set()
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            text = normalise_text(part)
            if text:
                levels.add(mapping.get(text, text))
    return levels


def _is_numeric(series: pd.Series) -> bool:
    """Numbers, or text in which every present cell is a number (a table keeps cells as text)."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    present = series.dropna()
    return len(present) > 0 and bool(pd.to_numeric(present, errors="coerce").notna().all())


def validation_levels(series: pd.Series, min_cell: int, max_levels: int) -> list[str]:
    """The labels of the levels that at least ``min_cell`` rows have, most frequent first, at most
    ``max_levels`` of them. Labels only: no count leaves this function."""
    counts: dict[str, int] = {}
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            text = normalise_text(part)
            if text:
                counts[text] = counts.get(text, 0) + 1
    shown = sorted((t for t, n in counts.items() if n >= min_cell), key=lambda t: (-counts[t], t))
    return shown[:max_levels]


def pair_overlap(
    primary_col: pd.Series, validation_col: pd.Series, value_map: Mapping[str, str] | None = None
) -> float:
    """The share of the primary's levels that the validation column also has."""
    if _is_numeric(primary_col) and _is_numeric(validation_col):
        return 1.0
    mine = _levels(primary_col, value_map)
    if not mine:
        return 0.0
    return round(len(mine & _levels(validation_col, None)) / len(mine), 4)
