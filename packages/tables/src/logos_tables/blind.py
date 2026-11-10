"""Leakage suspects: columns that predict the outcome almost perfectly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from logos_tables.harmonise import is_numeric

_MAX_LEVELS = 50
_BIN_ROWS = 20  # fewest rows per quantile bin of a numeric column read against a category
FLAG = "near-perfect prediction: leakage suspect"


def _cramers_v(a: pd.Series, b: pd.Series) -> float | None:
    both = pd.concat([a, b], axis=1).dropna()
    if both.empty:
        return None
    table = pd.crosstab(both.iloc[:, 0], both.iloc[:, 1]).to_numpy(dtype=float)
    if min(table.shape) < 2:
        return None
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    chi2 = float(((table - expected) ** 2 / expected).sum())
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def _binned(numbers: pd.Series) -> pd.Series:
    """The column in at most ``_MAX_LEVELS`` bins of equal row counts, each of at least
    ``_BIN_ROWS`` rows; tied edges merge bins. Fewer, wider bins would let a category cut from the
    column straddle the bin edges and read as a partial association."""
    bins = min(_MAX_LEVELS, max(2, int(numbers.notna().sum()) // _BIN_ROWS))
    return pd.qcut(numbers, bins, duplicates="drop").astype(object)


def _association(frame: pd.DataFrame, outcome: str, column: str) -> float | None:
    a, b = frame[outcome], frame[column]
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        # Spearman is the Pearson correlation of the ranks, so no extra library is needed
        both = pd.concat([a, b], axis=1).dropna()
        value = both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())
        return None if pd.isna(value) else abs(float(value))
    # a category cut from a number is a function of it: the number side is binned so that the
    # pair is read as two categories
    if pd.api.types.is_numeric_dtype(a) and a.nunique() > _MAX_LEVELS:
        a = _binned(a)
    if pd.api.types.is_numeric_dtype(b) and b.nunique() > _MAX_LEVELS:
        b = _binned(b)
    if a.nunique() > _MAX_LEVELS or b.nunique() > _MAX_LEVELS:
        raise _TooManyLevels
    return _cramers_v(a, b)


class _TooManyLevels(Exception):
    """A pair with a side of more than ``_MAX_LEVELS`` levels, which no measure here reads."""


def leakage_screen(
    frame: pd.DataFrame, outcome: str, columns: Sequence[str], threshold: float
) -> tuple[list[dict[str, Any]], list[str]]:
    """The flag of each column whose association with the outcome reaches ``threshold``, and the
    columns whose association could not be measured because a side has too many levels.

    The association itself is never returned. A table read from a text file holds every cell as
    text, so a column of which every present cell is a number is typed as numbers first.
    """
    screened = [c for c in columns if c != outcome]
    typed = frame[[outcome, *screened]].copy()
    for name in typed.columns:
        if not pd.api.types.is_numeric_dtype(typed[name]) and is_numeric(typed[name]):
            typed[name] = pd.to_numeric(typed[name])
    flags, unread = [], []
    for column in screened:
        try:
            value = _association(typed, outcome, column)
        except _TooManyLevels:
            unread.append(column)
            continue
        if value is not None and value >= threshold:
            flags.append({"column": column, "flag": FLAG})
    return flags, unread


def leakage_flags(
    frame: pd.DataFrame, outcome: str, columns: Sequence[str], threshold: float
) -> list[dict[str, Any]]:
    """The flags of ``leakage_screen``."""
    return leakage_screen(frame, outcome, columns, threshold)[0]
