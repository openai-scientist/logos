"""Comparing a primary source with a validation source without joining them."""

from __future__ import annotations

import re
from collections.abc import Mapping

import pandas as pd

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', " ": " "})


def normalise_text(value: str) -> str:
    """Straight quotes, plain spaces, single spacing, no edge whitespace."""
    return re.sub(r"\s+", " ", value.translate(_QUOTES)).strip()


def level_set(series: pd.Series, value_map: Mapping[str, str] | None = None) -> set[str]:
    """The normalised levels of a column, each part of a ``;``-separated cell counted as a level,
    mapped through ``value_map`` (keys and values normalised first)."""
    mapping = {normalise_text(k): normalise_text(v) for k, v in (value_map or {}).items()}
    levels: set[str] = set()
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            text = normalise_text(part)
            if text:
                levels.add(mapping.get(text, text))
    return levels


def numbers_of(series: pd.Series) -> pd.Series:
    """``pd.to_numeric(series, errors="coerce")`` with each distinct text read once: a survey
    column holds a few hundred distinct texts over tens of thousands of rows, and a text reads the
    same whatever the cells around it are."""
    if not pd.api.types.is_string_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    codes, texts = pd.factorize(series)
    if len(texts) == 0:
        return pd.to_numeric(series, errors="coerce")
    parsed = pd.to_numeric(pd.Series(texts), errors="coerce")
    return pd.Series(
        parsed.array.take(codes, allow_fill=True), index=series.index, name=series.name
    )


def is_numeric(series: pd.Series) -> bool:
    """Numbers, or text in which every present cell is a number (a table keeps cells as text)."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    present = series.dropna()
    return len(present) > 0 and bool(numbers_of(present).notna().all())


def overlap_share(mine: set[str], theirs: set[str]) -> float:
    """The share of ``mine`` that ``theirs`` also has; 0 when ``mine`` is empty."""
    return round(len(mine & theirs) / len(mine), 4) if mine else 0.0


def range_overlap(mine: pd.Series, theirs: list[str]) -> float:
    """How far two number columns share a scale: the share of my distinct values inside their
    range, or of theirs inside mine, whichever is smaller; 0 when either side has no number. Both
    directions count, so ages are not on the scale of incomes because they fit inside it."""
    a = pd.Series(pd.to_numeric(mine.dropna(), errors="coerce").dropna().unique())
    b = pd.Series(pd.to_numeric(pd.Series(theirs, dtype="object"), errors="coerce").dropna())
    if a.empty or b.empty:
        return 0.0
    share_a = float(a.between(b.min(), b.max()).mean())
    share_b = float(b.between(a.min(), a.max()).mean())
    return round(min(share_a, share_b), 4)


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
