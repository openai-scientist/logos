"""The checks of a blind review: what an analyst may learn of the data before the results are
unsealed, as a blind review of a trial looks at the data without splitting the outcome by arm.

Each operation here takes ``outcomes``, the outcomes of the sealed analysis, and reads an outcome
only alone (its own distribution, pooled over every arm) or through its empty cells. An outcome
named where the operation would read its values together with another column answers
``OUTCOME_JOINT`` and nothing is computed. So no answer holds a statistic of an outcome together
with the exposure or a covariate: shuffling the present values of an outcome among its rows leaves
every answer as it is, which ``logos_tables.firewall`` checks again before an answer leaves.

The checks: ``marginals`` (the distribution, units and range of each column), ``balance`` (the
standardised differences of the covariates between the exposure arms), ``positivity`` (whether
every arm occurs across the values of each covariate), ``sparsity`` (levels with few rows),
``missing_by`` (the share of empty cells by exposure arm and by covariate) and ``reliability``
(Cronbach's alpha of a scale of several items). Only names, labels of at least ``min_cell`` rows,
counts and shares leave; a number that may be negative leaves as a size and a sign."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_contract.disclosure import zero_count_shown
from pydantic import BaseModel, Field

from logos_tables.harmonise import is_numeric, numbers_of
from logos_tables.profiling import number_statistics, number_tails, summary_floor
from logos_tables.relations import UNKNOWN_COLUMN, Rows, _part_rows

Answer = dict[str, Any]

#: What a check answers when its arguments would make it read an outcome with another column.
OUTCOME_JOINT = (
    "outcome_joint: a blind check reads an outcome only alone or through its empty cells, so an "
    "outcome cannot be the exposure, a covariate, a grouping column or an item of a scale"
)
TOO_FEW_ROWS = "too_few_rows"
#: An absolute standardised difference above this marks a covariate as imbalanced (Austin 2009).
IMBALANCE_AT = 0.1
_TERTILES = ("low", "middle", "high")


class _Blind(BaseModel):
    outcomes: list[str] = Field(min_length=1)  # read alone or through their empty cells only
    min_cell: int = Field(ge=1)  # a label or a count of fewer rows does not leave
    rows: Rows | None = None  # absent: every row of the table


class _Columns(_Blind):
    columns: list[str]
    # a univariate count names no outcome when the question maps none (a gap): the rows are those
    # of the run's split, whose mask the caller may pin by its digest
    outcomes: list[str] = []


class _Sparsity(_Columns):
    below: int = Field(ge=1)  # a level of fewer rows is sparse


class _Arms(_Blind):
    exposure: str
    covariates: list[str] = []
    max_levels: int = Field(20, ge=2)  # most levels of a categorical exposure or covariate
    outcomes: list[str] = []  # none while the question maps no outcome


class _MissingBy(_Blind):
    exposure: str
    columns: list[str]  # read only through their empty cells, so they may be outcomes
    by: list[str] = []  # covariates whose levels (or thirds, for numbers) group the rows
    max_levels: int = Field(20, ge=2)
    outcomes: list[str] = []  # none while the question maps no outcome


class _Reliability(_Blind):
    items: list[str] = Field(min_length=2)


def _signed(x: float) -> Answer:
    return {"abs": abs(x), "negative": x < 0}


def _rows(frame: pd.DataFrame, a: _Blind, named: list[str]) -> pd.DataFrame | Answer:
    """The rows the check reads, or an error answer when a named column is not in the table."""
    if not set(named) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    try:
        return _part_rows(frame, a.rows)
    except ValueError:  # the split is by a unit column the table lacks
        return {"error": UNKNOWN_COLUMN}


def _numbers(cells: pd.Series) -> pd.Series | None:
    """The cells as numbers when every present cell is one, else None."""
    if not is_numeric(cells):
        return None
    numbers = numbers_of(cells).astype(float)
    return numbers.mask(~np.isfinite(numbers))


def _texts(cells: pd.Series) -> pd.Series:
    return cells.astype("string").str.strip().where(cells.notna())


def _groups(cells: pd.Series, max_levels: int) -> pd.Series | None:
    """The group of each row: the third of a numeric column with more than two values (fewer
    groups when ties leave fewer cut points), otherwise the column's own value as text. None when a
    categorical column has more than ``max_levels`` levels."""
    numbers = _numbers(cells)
    if numbers is not None and numbers.nunique() > 2:
        codes = pd.qcut(numbers, 3, labels=False, duplicates="drop")
        top = int(codes.max()) + 1 if codes.notna().any() else 0
        words = _TERTILES if top == 3 else _TERTILES[::2][:top]
        return codes.map(dict(enumerate(words)))
    text = _texts(cells)
    return None if text.nunique() > max_levels else text


def _arms(cells: pd.Series, a: _Arms | _MissingBy) -> tuple[pd.Series, dict[str, int], int] | None:
    """The arm of each row, the rows of each arm of at least ``min_cell`` rows, and the arms left
    out because they have fewer. None when the exposure has too many levels."""
    groups = _groups(cells, a.max_levels)
    if groups is None:
        return None
    counts = groups.value_counts()
    kept = {str(k): int(n) for k, n in sorted(counts.items()) if n >= a.min_cell}
    return groups.where(groups.isin(list(kept))), kept, int((counts < a.min_cell).sum())


def _outcome_read(a: _Blind, *named: str) -> bool:
    return bool(set(named) & set(a.outcomes))


def marginals(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The distribution of each column of ``columns``, an outcome pooled over every arm: the
    filled and empty cells, and for numbers the statistics a card shows (each a size and a sign),
    whether all are whole numbers, or for a category the rows of each level of at least
    ``min_cell`` rows and how many levels have fewer (``unlisted``)."""
    a = _Columns.model_validate(args)
    rows = _rows(frame, a, a.columns)
    if isinstance(rows, dict):
        return rows
    found: Answer = {}
    for name in a.columns:
        cells = rows[name]
        filled = cells.dropna()
        entry: Answer = {"n": int(len(filled)), "missing": int(cells.isna().sum())}
        numbers = _numbers(filled) if len(filled) else None
        if numbers is not None:
            numbers = numbers.dropna()
            stats = None
            if len(numbers) >= summary_floor(a.min_cell):
                low, high = number_tails(numbers)
                shown = {**number_statistics(numbers), "p1": low, "p99": high}
                stats = {k: None if v is None else _signed(v) for k, v in shown.items()}
            whole = bool(len(numbers)) and bool((numbers == np.round(numbers)).all())
            zeros = zero_count_shown(int((numbers == 0).sum()), len(numbers), a.min_cell)
            entry |= {
                "kind": "numeric",
                "statistics": stats,
                "integer": whole,
                "n_zero": zeros,
                "distinct": int(numbers.nunique()),
            }
        else:
            counts = _texts(filled).value_counts()
            shown = {str(k): int(n) for k, n in counts.items() if n >= a.min_cell}
            hidden = int(counts[counts < a.min_cell].sum())
            # the rows left unlisted are never fewer than min_cell, so ``n`` less the levels
            # shown is no small count
            while 0 < hidden < a.min_cell and shown:
                smallest = min(shown, key=lambda k: (shown[k], k))
                hidden += shown.pop(smallest)
            entry |= {
                "kind": "categorical",
                "levels": [{"label": k, "count": n} for k, n in sorted(shown.items())],
                "unlisted": len(counts) - len(shown),
            }
        found[name] = entry
    return {"marginals": found}


def _smd(left: pd.Series, right: pd.Series) -> float | None:
    """The absolute standardised mean difference of two groups of numbers (pooled spread of the
    two variances); None when neither varies."""
    spread = np.sqrt((left.var(ddof=1) + right.var(ddof=1)) / 2)
    if not np.isfinite(spread) or spread <= 0:
        return None
    return float(abs(left.mean() - right.mean()) / spread)


def _level_smd(left: pd.Series, right: pd.Series) -> float | None:
    """The largest absolute standardised difference of the share of a level between two groups
    of categories (Austin 2009); None when no level differs in a way that can be scaled."""
    found = []
    for level in set(left.dropna()) | set(right.dropna()):
        p, q = float((left == level).mean()), float((right == level).mean())
        spread = np.sqrt((p * (1 - p) + q * (1 - q)) / 2)
        if spread > 0:
            found.append(abs(p - q) / spread)
    return max(found) if found else None


def balance(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """For each covariate, the largest absolute standardised difference between two arms of the
    exposure, and the covariates above ``IMBALANCE_AT``. A numeric
    exposure with more than two values is cut in thirds. No outcome is read."""
    a = _Arms.model_validate(args)
    if _outcome_read(a, a.exposure, *a.covariates):
        return {"error": OUTCOME_JOINT}
    rows = _rows(frame, a, [a.exposure, *a.covariates])
    if isinstance(rows, dict):
        return rows
    found = _arms(rows[a.exposure], a)
    if found is None:
        return {"balance": {"exposure": a.exposure, "reason": "many_levels"}}
    arm, kept, suppressed = found
    labels = list(kept)
    covariates: Answer = {}
    for name in a.covariates:
        numbers = _numbers(rows[name])
        cells = numbers if numbers is not None else _texts(rows[name])
        groups = [cells[arm == label].dropna() for label in labels]
        differences = []
        for i, left in enumerate(groups):
            for right in groups[i + 1 :]:
                if len(left) < 2 or len(right) < 2:
                    continue
                found_smd = _smd(left, right) if numbers is not None else _level_smd(left, right)
                if found_smd is not None:
                    differences.append(found_smd)
        covariates[name] = {"smd": max(differences) if differences else None}
    imbalanced = [n for n, e in covariates.items() if (e["smd"] or 0) > IMBALANCE_AT]
    return {
        "balance": {
            "exposure": a.exposure,
            "arms": kept,
            "suppressed": suppressed,
            "covariates": covariates,
            "imbalanced": imbalanced,
            "threshold": IMBALANCE_AT,
        }
    }


def positivity(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """Whether every arm of the exposure occurs across each covariate. A numeric covariate: the
    largest share of an arm's rows outside the range the other arms cover (``outside_share``). A
    categorical one: its levels, the levels where an arm has no row (``empty_cells``) and those
    where an arm has fewer than ``min_cell`` rows (``thin_cells``). No outcome is read."""
    a = _Arms.model_validate(args)
    if _outcome_read(a, a.exposure, *a.covariates):
        return {"error": OUTCOME_JOINT}
    rows = _rows(frame, a, [a.exposure, *a.covariates])
    if isinstance(rows, dict):
        return rows
    found = _arms(rows[a.exposure], a)
    if found is None:
        return {"positivity": {"exposure": a.exposure, "reason": "many_levels"}}
    arm, kept, suppressed = found
    covariates: Answer = {}
    for name in a.covariates:
        numbers = _numbers(rows[name])
        if numbers is not None:
            outside = []
            for label in kept:
                mine = numbers[arm == label].dropna()
                others = numbers[arm.notna() & (arm != label)].dropna()
                if len(mine) and len(others):
                    beyond = (mine < others.min()) | (mine > others.max())
                    outside.append(float(beyond.mean()))
            covariates[name] = {
                "kind": "numeric",
                "outside_share": max(outside) if outside else None,
            }
            continue
        cells = _texts(rows[name])
        if cells.nunique() > a.max_levels:
            covariates[name] = {"kind": "categorical", "reason": "many_levels"}
            continue
        table = pd.crosstab(cells, arm)
        smallest = table.min(axis=1) if len(table.columns) else pd.Series(dtype=float)
        covariates[name] = {
            "kind": "categorical",
            "n_levels": int(len(table)),
            "empty_cells": int((smallest == 0).sum()),
            "thin_cells": int(((smallest > 0) & (smallest < a.min_cell)).sum()),
        }
    return {
        "positivity": {
            "exposure": a.exposure,
            "arms": kept,
            "suppressed": suppressed,
            "covariates": covariates,
        }
    }


def sparsity(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """For each categorical column of ``columns``, an outcome among them pooled over every arm:
    its levels, the levels of fewer than ``below`` rows and the rows in them (None when they are
    fewer than ``min_cell``). A numeric column answers the count of its distinct values."""
    a = _Sparsity.model_validate(args)
    rows = _rows(frame, a, a.columns)
    if isinstance(rows, dict):
        return rows
    found: Answer = {}
    for name in a.columns:
        numbers = _numbers(rows[name])
        if numbers is not None and numbers.nunique() > 2:
            found[name] = {"kind": "numeric", "distinct": int(numbers.nunique())}
            continue
        counts = _texts(rows[name]).value_counts()
        small = counts[counts < a.below]
        held = int(small.sum())
        found[name] = {
            "kind": "categorical",
            "n_levels": int(len(counts)),
            "n_sparse": int(len(small)),
            "n_in_sparse": held if held == 0 or held >= a.min_cell else None,
        }
    return {"sparsity": found}


def _shares(empty: pd.Series, groups: pd.Series, min_cell: int) -> dict[str, float]:
    """The share of empty cells in each group of at least ``min_cell`` rows."""
    shares: dict[str, float] = {}
    for label, rows in groups.dropna().groupby(groups.dropna()).groups.items():
        if len(rows) >= min_cell:
            shares[str(label)] = round(float(empty.loc[rows].mean()), 4)
    return dict(sorted(shares.items()))


def missing_by(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """For each column of ``columns`` (an outcome is read only through its empty cells): the share
    of empty cells, the share in each arm of the exposure, the largest gap between the arms
    (``spread``), and the share in each group of each column of ``by``."""
    a = _MissingBy.model_validate(args)
    if _outcome_read(a, a.exposure, *a.by):
        return {"error": OUTCOME_JOINT}
    rows = _rows(frame, a, [a.exposure, *a.columns, *a.by])
    if isinstance(rows, dict):
        return rows
    found_arms = _arms(rows[a.exposure], a)
    if found_arms is None:
        return {"missing_by": {"exposure": a.exposure, "reason": "many_levels"}}
    arm, _, _ = found_arms
    grouped = {b: _groups(rows[b], a.max_levels) for b in a.by}
    found: Answer = {}
    for name in a.columns:
        empty = rows[name].isna()
        arms = _shares(empty, arm, a.min_cell)
        found[name] = {
            "missing_share": round(float(empty.mean()), 4) if len(empty) else None,
            "arms": arms,
            "spread": round(max(arms.values()) - min(arms.values()), 4) if arms else None,
            "by": {
                b: _shares(empty, groups, a.min_cell)
                for b, groups in grouped.items()
                if groups is not None
            },
        }
    return {"missing_by": {"exposure": a.exposure, "columns": found}}


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha of the columns of ``items`` over its rows: k / (k - 1) times one less the
    sum of the item variances over the variance of the sum (sample variances)."""
    k = items.shape[1]
    total = items.sum(axis=1).var(ddof=1)
    if total <= 0:
        return float("nan")
    return float(k / (k - 1) * (1 - items.var(ddof=1).sum() / total))


def reliability(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """Cronbach's alpha of the numeric ``items`` over the rows complete on all of them, and the
    alpha with each item left out when there are three or more; each a size and a sign. No item
    may be an outcome."""
    a = _Reliability.model_validate(args)
    if _outcome_read(a, *a.items):
        return {"error": OUTCOME_JOINT}
    rows = _rows(frame, a, a.items)
    if isinstance(rows, dict):
        return rows
    numbers = {name: _numbers(rows[name]) for name in a.items}
    if any(v is None for v in numbers.values()):
        return {"reliability": {"items": len(a.items), "reason": "categorical"}}
    complete = pd.DataFrame(numbers).dropna()
    if len(complete) < summary_floor(a.min_cell):
        return {"reliability": {"items": len(a.items), "n": None, "reason": TOO_FEW_ROWS}}
    alpha = cronbach_alpha(complete)
    dropped: Answer = {}
    if len(a.items) >= 3:
        for name in a.items:
            left = cronbach_alpha(complete.drop(columns=name))
            dropped[name] = None if np.isnan(left) else _signed(round(left, 4))
    return {
        "reliability": {
            "items": len(a.items),
            "n": int(len(complete)),
            "alpha": None if np.isnan(alpha) else _signed(round(alpha, 4)),
            "alpha_if_dropped": dropped,
        }
    }
