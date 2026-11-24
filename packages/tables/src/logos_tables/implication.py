"""Whether one column is related to each of a few others given a set of columns, on the
exploration rows: the computation behind a test of what a stated role of a third column implies
(``logos_contract.handoff_decisions.implication_of``).

For each anchor the operation fits by least squares one column of the pair on the ``given``
columns, with and without the other column of the pair, and compares the two fits with the F test
of the added terms. The fitted column is the anchor when its cells are numbers, else the column,
else whichever of the two has two levels (read as 0 and 1). The other enters as a number, or as
the indicators of its levels but the first. A given column of labels enters by its indicators;
the given columns of numbers enter with their powers and products up to the third, since what
sets a column from the exposure and the outcome is rarely a straight line in them, and a straight
fit leaves a relation that is no relation of the pair. Each test states
the rows used, the share of the variance left by the given columns that the added terms explain
(``partial_r2``), the F statistic with its two degrees of freedom and its p value; a pair that
cannot be fitted is skipped with a fixed word.

A test may be asked its power: given a partial R squared the caller states for an anchor
(``against``), the chance that the F test at ``level`` sees a relation of that size on these rows,
from the noncentral F distribution with Cohen's noncentrality, f² = R²/(1 − R²) times the rows
(Cohen 1988, Statistical Power Analysis for the Behavioral Sciences, ch. 9; the convention of
statsmodels' ``FTestPower``, df_num + df_denom + 1 rows).

It reads the outcome with other columns, so it answers on the exploration rows alone: any other
``rows`` answer a fixed reason, whatever the state of the run (S2). No row and no cell value of one
row leaves."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from logos_tables.dominance import CONSTANT, EXPLORATION, EXPLORATION_ONLY, MANY_LEVELS
from logos_tables.relations import UNKNOWN_COLUMN, Rows, _numbers, _part_rows

OP = "partial_association"
#: Why a pair was not fitted: too few complete rows, a column with one value, a column of labels
#: with too many levels, no side that can be fitted as a number, or a fit with no residual.
TOO_FEW_ROWS = "too_few_rows"
NO_NUMERIC_SIDE = "no_numeric_side"
PERFECT_FIT = "perfect_fit"


class PartialArgs(BaseModel):
    column: str
    anchors: list[str]
    given: list[str] = []
    rows: Rows  # required: only the exploration part may be read
    min_rows: int = Field(30, ge=3)
    max_levels: int = Field(10, ge=2)
    #: The highest power of the given columns of numbers in the fit (see ``_given``).
    degree: int = Field(3, ge=1, le=3)
    #: A partial R squared per anchor, to state the power of its test against (see the module).
    against: dict[str, float] = {}
    level: float = Field(0.05, gt=0, lt=1)


#: The most given columns of numbers that enter with their products; more enter each alone.
JOINT_UP_TO = 3


def _terms(cells: pd.Series, max_levels: int) -> np.ndarray | str:
    """The cells as columns of a design: one column of numbers, or the indicators of the levels
    but the first; the fixed word of why they cannot enter."""
    numbers = _numbers(cells, [])
    if numbers.notna().all():
        return numbers.to_numpy(dtype=float)[:, None]
    texts = cells.astype(str)
    levels = sorted(texts.unique())
    if len(levels) > max_levels:
        return MANY_LEVELS
    return np.column_stack([(texts == level).to_numpy(dtype=float) for level in levels[1:]])


def _rss(y: np.ndarray, x: np.ndarray) -> tuple[float, int]:
    """The residual sum of squares of the least-squares fit of ``y`` on ``x``, and the rank."""
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ coef
    return float(residual @ residual), int(rank)


def _fitted(terms: np.ndarray | str) -> np.ndarray | None:
    """The terms as one column to fit: a number, or a two-level column read as 0 and 1."""
    if isinstance(terms, str) or terms.shape[1] != 1:
        return None
    return terms[:, 0]


def _given(rows: pd.DataFrame, given: list[str], a: PartialArgs) -> list[np.ndarray] | str:
    """The design of the given columns, with its constant: a column of labels as the indicators of
    its levels; the columns of numbers, each scaled to mean 0 and spread 1, as every product of
    them up to ``degree`` (each one's own powers alone when there are more than
    ``JOINT_UP_TO``)."""
    found = [np.ones((len(rows), 1))]
    numbers = []
    for name in given:
        terms = _terms(rows[name], a.max_levels)
        if isinstance(terms, str):
            return MANY_LEVELS
        if terms.shape[1] == 1 and not _is_labels(rows[name]):
            spread = terms[:, 0].std()
            numbers.append((terms[:, 0] - terms[:, 0].mean()) / (spread or 1.0))
        else:
            found.append(terms)
    if len(numbers) <= JOINT_UP_TO:
        powers = [
            p
            for p in itertools.product(range(a.degree + 1), repeat=len(numbers))
            if 0 < sum(p) <= a.degree
        ]
        found += [
            np.prod([n**k for n, k in zip(numbers, p, strict=True)], axis=0)[:, None]
            for p in powers
        ]
    else:
        found += [n[:, None] ** k for n in numbers for k in range(1, a.degree + 1)]
    return found


def power(r2: float, df_num: int, df_den: int, level: float) -> float:
    """The power of the F test of ``df_num`` and ``df_den`` degrees of freedom at ``level``
    against a partial R squared ``r2`` (see the module)."""
    f2 = r2 / (1.0 - r2)
    critical = stats.f.isf(level, df_num, df_den)
    return float(stats.ncf.sf(critical, df_num, df_den, f2 * (df_num + df_den + 1)))


def _is_labels(cells: pd.Series) -> bool:
    return bool(_numbers(cells, []).isna().any())


def partial_test(part: pd.DataFrame, column: str, anchor: str, given: list[str], a: PartialArgs):
    """The test of ``column`` with ``anchor`` given ``given`` on ``part``, or the word of why it
    was skipped."""
    rows = part[[column, anchor, *given]].dropna()
    if len(rows) < a.min_rows:
        return TOO_FEW_ROWS
    sides = {name: _terms(rows[name], a.max_levels) for name in (column, anchor)}
    if any(isinstance(t, str) for t in sides.values()):
        return MANY_LEVELS
    if any(t.shape[1] == 0 or np.ptp(t, axis=0).max() == 0 for t in sides.values()):
        return CONSTANT
    y_name = next((n for n in (anchor, column) if _fitted(sides[n]) is not None), None)
    if y_name is None:
        return NO_NUMERIC_SIDE
    other = column if y_name == anchor else anchor
    base = _given(rows, given, a)
    if isinstance(base, str):
        return base
    x0 = np.column_stack(base)
    x1 = np.column_stack([x0, sides[other]])
    y = _fitted(sides[y_name])
    rss0, rank0 = _rss(y, x0)
    rss1, rank1 = _rss(y, x1)
    df_num, df_den = rank1 - rank0, len(rows) - rank1
    if df_num < 1 or df_den < 1 or rss0 <= 0:
        return CONSTANT
    if rss1 <= 0:
        return PERFECT_FIT
    f = max(rss0 - rss1, 0.0) / df_num / (rss1 / df_den)
    return {
        "anchor": anchor,
        "n": len(rows),
        "partial_r2": max(rss0 - rss1, 0.0) / rss0,
        "statistic": f,
        "df": df_num,
        "df_resid": df_den,
        "p_value": float(stats.f.sf(f, df_num, df_den)),
    }


def partial_association(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    """The operation ``partial_association`` (see the module)."""
    a = PartialArgs.model_validate(args)
    if a.rows.parts != [EXPLORATION]:
        return {OP: {"reason": EXPLORATION_ONLY}}
    named = {a.column, *a.anchors, *a.given, *([a.rows.unit_column] if a.rows.unit_column else [])}
    if not named <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    part = _part_rows(frame, a.rows)
    tests, skipped = [], []
    for anchor in dict.fromkeys(a.anchors):
        if anchor == a.column or anchor in a.given:
            continue
        found = partial_test(part, a.column, anchor, [g for g in a.given if g != a.column], a)
        if isinstance(found, str):
            skipped.append({"anchor": anchor, "reason": found})
            continue
        implied = a.against.get(anchor)
        if implied is not None and 0 < implied < 1:
            found["implied_r2"] = implied
            found["power"] = power(implied, found["df"], found["df_resid"], a.level)
        tests.append(found)
    return {OP: {"column": a.column, "tests": tests, "skipped": skipped, "n_rows": len(part)}}
