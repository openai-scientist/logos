"""Leakage suspects: columns that predict the outcome almost perfectly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.jobs import LEAKAGE_FLAG

from logos_tables.harmonise import is_numeric, numbers_of

_MAX_LEVELS = 50
_FULL_CELLS = 5  # mean rows per cell from which Cramér's V needs no correction for chance
_BIN_ROWS = 20  # fewest rows per quantile bin of a numeric column read against a category
FLAG = LEAKAGE_FLAG


def _cramers_v(a: pd.Series, b: pd.Series) -> float | None:
    """Cramér's V with the bias correction of Bergsma (2013), as ``DescTools::CramerV`` and
    ``rcompanion::cramerV(bias.correct = TRUE)`` give it. The plain V of a table with about as many
    levels as rows is 1 for any two columns, so a column filled on a few rows with a value of its
    own would read as a copy of the outcome. A table with at least ``_FULL_CELLS`` rows per cell on
    average keeps the plain V."""
    both = pd.concat([a, b], axis=1).dropna()
    if both.empty:
        return None
    table = pd.crosstab(both.iloc[:, 0], both.iloc[:, 1]).to_numpy(dtype=float)
    rows, cols = table.shape
    n = table.sum()
    if min(rows, cols) < 2 or n < 2:
        return None
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / n
    phi2 = float(((table - expected) ** 2 / expected).sum()) / n
    if n >= _FULL_CELLS * rows * cols:  # cells so full that chance adds nothing worth removing
        return float(np.sqrt(phi2 / (min(rows, cols) - 1)))
    phi2 = max(0.0, phi2 - (rows - 1) * (cols - 1) / (n - 1))
    rows_hat = rows - (rows - 1) ** 2 / (n - 1)
    cols_hat = cols - (cols - 1) ** 2 / (n - 1)
    room = min(rows_hat, cols_hat) - 1
    return float(np.sqrt(phi2 / room)) if room > 0 else None


def _binned(numbers: pd.Series) -> pd.Series:
    """The column in at most ``_MAX_LEVELS`` bins of equal row counts, each of at least
    ``_BIN_ROWS`` rows; tied edges merge bins. Fewer, wider bins would let a category cut from the
    column straddle the bin edges and read as a partial association."""
    bins = min(_MAX_LEVELS, max(2, int(numbers.notna().sum()) // _BIN_ROWS))
    return pd.qcut(numbers, bins, duplicates="drop").astype(object)


def _association(frame: pd.DataFrame, outcome: str, column: str) -> float | None:
    a, b = frame[outcome], frame[column]
    if _both_numeric(a, b):
        # Spearman is the Pearson correlation of the ranks, so no extra library is needed
        both = pd.concat([a, b], axis=1).dropna()
        value = both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())
        return None if pd.isna(value) else abs(float(value))
    return _cramers_v(*_categorical_pair(a, b))


def _both_numeric(a: pd.Series, b: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)


def _categorical_pair(a: pd.Series, b: pd.Series) -> tuple[pd.Series, pd.Series]:
    # a category cut from a number is a function of it: the number side is binned so that the
    # pair is read as two categories
    if pd.api.types.is_numeric_dtype(a) and a.nunique() > _MAX_LEVELS:
        a = _binned(a)
    if pd.api.types.is_numeric_dtype(b) and b.nunique() > _MAX_LEVELS:
        b = _binned(b)
    if a.nunique() > _MAX_LEVELS or b.nunique() > _MAX_LEVELS:
        raise _TooManyLevels
    return a, b


class _TooManyLevels(Exception):
    """A pair with a side of more than ``_MAX_LEVELS`` levels, which no measure here reads."""


Scan = tuple[dict[str, float], list[str]]


def associations(frame: pd.DataFrame, outcome: str, columns: Sequence[str]) -> Scan:
    """The association of each column with the outcome, and the columns whose association could not
    be measured because a side has too many levels. A table read from a text file holds every cell
    as text, so a column of which every present cell is a number is typed as numbers first."""
    screened = [c for c in columns if c != outcome]
    typed = _typed(frame, [outcome, *screened])
    measured: dict[str, float] = {}
    unread: list[str] = []
    for column in screened:
        try:
            value = _association(typed, outcome, column)
        except _TooManyLevels:
            unread.append(column)
            continue
        if value is not None:
            measured[column] = value
    return measured, unread


def _typed(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    typed = frame[list(names)].copy()
    for name in names:
        if not pd.api.types.is_numeric_dtype(typed[name]) and is_numeric(typed[name]):
            typed[name] = numbers_of(typed[name])
    return typed


def leakage_support(frame: pd.DataFrame, outcome: str, flagged: Sequence[str]) -> dict[str, int]:
    """Local evidence for flagged pairs only, using the same inputs as their association."""
    typed = _typed(frame, [outcome, *flagged])
    support = {}
    for name in flagged:
        a, b = typed[outcome], typed[name]
        numeric = _both_numeric(a, b)
        if not numeric:
            a, b = _categorical_pair(a, b)
        both = pd.concat([a, b], axis=1).dropna()
        groups = [key for key in both if not numeric or both[key].nunique() <= _MAX_LEVELS]
        counts = both.value_counts(subset=groups) if groups else None
        cells = len(both) if counts is None else int(counts.min()) if len(counts) else 0
        absent = len(frame) - len(both)
        support[name] = min(cells, absent) if absent else cells
    return support


def leakage_screen(
    frame: pd.DataFrame,
    outcome: str,
    columns: Sequence[str],
    threshold: float,
    scan: Scan | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The flag of each column whose association with the outcome reaches ``threshold``, and the
    columns whose association could not be measured because a side has too many levels. ``scan`` is
    ``associations`` of the same arguments when the caller already holds it.

    The association itself is never returned."""
    measured, unread = scan or associations(frame, outcome, columns)
    return [{"column": c, "flag": FLAG} for c, v in measured.items() if v >= threshold], unread


def unconfirmed_screen(
    frame: pd.DataFrame,
    outcome: str,
    columns: Sequence[str],
    low: float,
    high: float,
    scan: Scan | None = None,
) -> list[str]:
    """The columns whose association with the outcome is at least ``low`` and below ``high`` (the
    level from which ``leakage_screen`` already flags a column). Only the names are returned.
    ``scan`` is ``associations`` of the same arguments when the caller already holds it."""
    measured, _ = scan or associations(frame, outcome, columns)
    return [c for c, v in measured.items() if low <= v < high]


def leakage_flags(
    frame: pd.DataFrame, outcome: str, columns: Sequence[str], threshold: float
) -> list[dict[str, Any]]:
    """The flags of ``leakage_screen``."""
    return leakage_screen(frame, outcome, columns, threshold)[0]
