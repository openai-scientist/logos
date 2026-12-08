"""Moved to ``logos_data.screening.model``; the names stay importable from here. Only the rows of
the old exploration split are added here, since they are read through ``relations.Rows``."""

from __future__ import annotations

from logos_data.screening.model import (
    CHECK_FAILED,
    COMPLETENESS,
    CONFORMANCE,
    DECIMALS,
    MAJOR,
    MINOR,
    NO_EXPLORATION_ROWS,
    NO_OUTCOME,
    NOT_FINITE,
    NOT_READ,
    NOT_ROWS,
    PLAUSIBILITY,
    TOO_FEW_ROWS,
    Answer,
    Category,
    Check,
    Clear,
    Found,
    Gate,
    Hit,
    PositivityPair,
    Severity,
    Skip,
    Table,
    shown_share,
)
from logos_data.screening.model import ScreeningArgs as _Thresholds

from logos_tables.relations import Rows


class ScreeningArgs(_Thresholds):
    # when set, every check that reads the values of a column reads only these rows: the
    # exploration part of the split, so the rows that confirm never shape a finding; a check that
    # reads only which cells are empty still counts them on every row
    rows: Rows | None = None


__all__ = [
    "CHECK_FAILED",
    "COMPLETENESS",
    "CONFORMANCE",
    "DECIMALS",
    "MAJOR",
    "MINOR",
    "NO_EXPLORATION_ROWS",
    "NO_OUTCOME",
    "NOT_FINITE",
    "NOT_READ",
    "NOT_ROWS",
    "PLAUSIBILITY",
    "TOO_FEW_ROWS",
    "Answer",
    "Category",
    "Check",
    "Clear",
    "Found",
    "Gate",
    "Hit",
    "PositivityPair",
    "ScreeningArgs",
    "Severity",
    "Skip",
    "Table",
    "shown_share",
]
