"""Columns that name a unit of observation, found from the data and not from the column name."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from logos_data.cells import ids, main_unit, unit_codes

_MIN_SUPPORT = 2  # other columns that must stay constant within every unit
_SAMPLE_UNITS = 2000  # repeated units tested for that constancy
_NO_CODE = np.iinfo(np.int32).max  # above every code, so a missing cell is never a unit's smallest


def whole_units(table: pd.DataFrame, declared: list[str]) -> tuple[str, np.ndarray, str] | None:
    """The unit to keep whole when chance is drawn or folds are cut: the column that names it, a
    code for each row, and what that leaves untold (empty when nothing). None when no column is
    declared a unit or no unit has two rows."""
    if not declared:
        return None
    codes = unit_codes(ids(table, declared), declared)
    name = main_unit(codes)
    if len(np.unique(codes[name])) == len(table):
        return None
    left = [c for c in codes if c != name]
    untold = f"rows that share a value of {', '.join(left)} are still read as independent"
    return name, codes[name], untold if left else ""


def _constant_within(codes: np.ndarray, rows: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """For each column of ``answers`` (the codes of ``pd.factorize``, negative for a missing cell),
    whether it has one value within every unit of ``rows`` and at least two values across them. A
    missing cell takes no part. All columns are read at once: the rows are sorted by unit once, and
    the smallest and largest code of every unit decide. A column that varies within one of the
    first ``_FIRST_UNITS`` units varies within one of all: only the others are read on every row."""
    first = rows[np.isin(codes[rows], np.unique(codes[rows])[:_FIRST_UNITS])]
    maybe = np.flatnonzero(_same_in_each(codes, first, answers)[0])
    out = np.zeros(answers.shape[1], dtype=bool)
    if maybe.size:
        same, low, high = _same_in_each(codes, rows, answers[:, maybe])
        out[maybe] = same & (low.min(axis=0) < high.max(axis=0))
    return out


#: the units read first, to set aside the columns that vary within one of them
_FIRST_UNITS = 20


def _same_in_each(
    codes: np.ndarray, rows: np.ndarray, answers: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whether each column of ``answers`` has one value within each unit of ``rows``, with the
    smallest and largest code of each unit."""
    order = rows[np.argsort(codes[rows], kind="stable")]
    units = codes[order]
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    seen = answers[order]
    high = np.maximum.reduceat(seen, starts, axis=0)
    low = np.minimum.reduceat(np.where(seen < 0, _NO_CODE, seen), starts, axis=0)
    return ((high < 0) | (high == low)).all(axis=0), low, high


def _coarsens_a_finer_column(frame: pd.DataFrame, name: str, n_units: int) -> bool:
    """True when another repeating column with more distinct values fixes ``name`` in every row:
    ``name`` is then a grouping of that column (an age group of an age), not a unit."""
    codes, _ = pd.factorize(frame[name])
    for other in frame.columns:
        if other == name:
            continue
        finer, _ = pd.factorize(frame[other])
        valid = (finer >= 0) & (codes >= 0)
        n_finer = len(np.unique(finer[finer >= 0]))
        if n_finer <= n_units or n_finer * 2 > int((finer >= 0).sum()):
            continue
        within = pd.Series(codes[valid]).groupby(finer[valid]).nunique()
        if bool((within <= 1).all()):
            return True
    return False


def unit_candidates(frame: pd.DataFrame, identifiers: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The columns whose values repeat on average at least twice and that behave as a unit: at
    least ``_MIN_SUPPORT`` other columns hold one value within every unit and differ between
    units, as a person's sex and birth year do across the person's rows. A column such as
    ``gender`` repeats too, but no other column is constant within its values. Each entry has the
    ``column``, its number of units (``n_units``) and its valid rows (``n_rows``). A column that
    another repeating column with more values fixes (an age group beside an age) is a grouping and
    is left out. Only the first ``_SAMPLE_UNITS`` repeated units are tested."""
    skip = set(identifiers)
    found: list[dict[str, Any]] = []
    if frame.empty:
        return found
    answers = np.column_stack([pd.factorize(frame[c])[0] for c in frame.columns]).astype(np.int32)
    for place, name in enumerate(frame.columns):
        if name in skip:
            continue
        codes = answers[:, place]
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
        constant = _constant_within(codes, rows, answers)
        constant[place] = False
        if constant.sum() >= _MIN_SUPPORT and not _coarsens_a_finer_column(frame, name, n_units):
            found.append({"column": str(name), "n_units": n_units, "n_rows": n_valid})
    return found
