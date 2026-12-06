"""How much of each column the other columns of one set explain: the variance inflation factor.

The operation takes the exposure of a hypothesis and the columns that adjust its estimate, and
never an outcome: its arguments hold no outcome column, so no answer can relate a column to a
result. Over the rows it reads (with ``rows``, those of the named parts of the split, so a
confirmation row stays out; without it every row) and the rows complete in every column, it
answers for each column ``1 / (1 - R squared)`` of the regression of that column on all the others
and an intercept. A categorical column enters as the dummies of every level but the first, and its
factor is the largest of its dummies. A column that is an exact copy of a combination of the
others has no finite factor; the answer holds ``VIF_CAP`` for it, so the number stays finite.
Only column names, factors and row counts leave. Given the ``outcomes`` of a sealed analysis, a set
that names one of them answers ``OUTCOME_JOINT`` and nothing is computed."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.blind_review import OUTCOME_JOINT
from logos_tables.relations import (
    DECIMALS,
    UNKNOWN_COLUMN,
    Column,
    Rows,
    _numbers,
    _part_rows,
    _texts,
)

Answer = dict[str, Any]

CONSTANT = "constant"
MANY_LEVELS = "many_levels"
TOO_FEW_ROWS = "too_few_rows"
#: The factor of a column that the others reproduce exactly.
VIF_CAP = 1_000_000.0


class CollinearityArgs(BaseModel):
    exposure: Column
    covariates: list[Column]
    min_cell: int = Field(ge=1)  # complete rows the factors need, at least
    max_levels: int = Field(ge=2)  # most levels of a categorical column
    rows: Rows | None = None  # absent: every row of the table
    # the outcomes of a sealed analysis: none may be in the set, so the factors stay blind to them
    outcomes: list[str] = []


def _cells(frame: pd.DataFrame, column: Column) -> pd.Series:
    return (
        _numbers(frame[column.name], column.missing)
        if column.kind == "numeric"
        else _texts(frame[column.name], column.missing)
    )


def factors(design: np.ndarray) -> list[float]:
    """The factor of each column of ``design`` (rows by columns, no intercept column): from the
    R squared of that column on the others and an intercept, capped at ``VIF_CAP``. One column has
    nothing to be explained by and gets 1."""
    n, p = design.shape
    spread = design.std(axis=0)
    z = (design - design.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    out: list[float] = []
    for j in range(p):
        if p == 1:
            out.append(1.0)
            continue
        others = np.delete(z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
        residual = float(((z[:, j] - others @ beta) ** 2).sum())
        total = float((z[:, j] ** 2).sum())
        unexplained = residual / total if total > 0 else 1.0
        out.append(VIF_CAP if unexplained <= 1.0 / VIF_CAP else min(1.0 / unexplained, VIF_CAP))
    return out


def collinearity(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``collinearity``: per column of the set, its factor (``vif``) over the ``n``
    complete rows, or the reason it was left out (``skipped``); the reason ``too_few_rows`` for
    the whole set when the complete rows are fewer than ``min_cell`` or than the columns need."""
    a = CollinearityArgs.model_validate(args)
    columns = [a.exposure, *a.covariates]
    if {c.name for c in columns} & set(a.outcomes):
        return {"error": OUTCOME_JOINT}
    if not {c.name for c in columns} <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    rows = _part_rows(frame, a.rows)
    cells = {c.name: _cells(rows, c) for c in columns}
    kept: list[Column] = []
    skipped: list[Answer] = []
    for c in columns:
        values = cells[c.name].dropna()
        if values.nunique() < 2:
            skipped.append({"column": c.name, "reason": CONSTANT})
        elif c.kind != "numeric" and values.nunique() > a.max_levels:
            skipped.append({"column": c.name, "reason": MANY_LEVELS})
        else:
            kept.append(c)
    complete = pd.DataFrame({c.name: cells[c.name] for c in kept}).dropna()
    n = int(len(complete))
    base = {"n": n, "vif": [], "skipped": skipped}
    if len(kept) < 2:
        return {"collinearity": base}
    parts: list[pd.DataFrame] = []
    owner: list[str] = []
    for c in kept:
        part = (
            complete[[c.name]].astype(float)
            if c.kind == "numeric"
            else pd.get_dummies(complete[c.name], drop_first=True, dtype=float)
        )
        parts.append(part)
        owner += [c.name] * part.shape[1]
    width = len(owner)
    if n < max(a.min_cell, width + 2):
        return {"collinearity": {**base, "reason": TOO_FEW_ROWS}}
    values = factors(pd.concat(parts, axis=1).to_numpy(float))
    worst = {c.name: 1.0 for c in kept}
    for name, v in zip(owner, values, strict=True):
        worst[name] = max(worst[name], v)
    return {
        "collinearity": {
            **base,
            "vif": [{"column": name, "vif": round(v, DECIMALS)} for name, v in worst.items()],
        }
    }
