"""Rules between columns that the table itself suggests, found by code so that no model has to
notice them. A candidate is a rule that almost every row obeys and a few rows break; a rule that no
row breaks is no contradiction and a rule that many rows break is no rule. The caller decides what
each candidate is worth: nothing here changes a value.

Six families, each with the columns it ties together (``columns``) and its parameters, as the check
kinds of a data dictionary take them:

- ``not_greater``: two numeric columns with one unit that rise together and are almost always in one
  order (found by ``order_candidates``);
- ``date_order``: two date columns, almost always in one order;
- ``sum_equals``: a total and two parts that add up to it in almost every row;
- ``conditional_max``: a number of years that stays under what the band of another column allows
  (an age band, started at ``start_age``);
- ``not_asked``: a column that is empty at the levels of a gate column in almost every row, and
  mostly filled elsewhere, so a few filled cells there are answers nobody should have given;
- ``conditional_levels``: a column that holds one value at a level of another column in almost
  every row, and not elsewhere.

Only the columns the question names (``anchors``) are tied to a rule: a candidate must touch one.
A column in ``mask_only`` is read only through whether each cell is empty, and only by
``not_asked``: no value of it, and no relation of its values, is read. The answer holds names,
level labels of at least ``min_rows`` rows, and counts; it is sorted, so it does not depend on the
order of the rows or of the columns."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from logos_data.checks import level_text, order_candidates
from logos_data.harmonise import numbers_of
from logos_data.params import Params
from logos_data.scales import read_scale

#: The thresholds of the rule search are fields of ``Params``, carried in each request (``_Ask``).


def _rule(
    family: str, columns: list[str], params: dict[str, Any], rows: int, violations: int
) -> dict[str, Any]:
    return {
        "family": family,
        "columns": columns,
        "params": params,
        "rows": int(rows),
        "violations": int(violations),
    }


def _share(violations: int, rows: int) -> float:
    return violations / rows if rows else 1.0


class _Cols:
    """The columns of the table as level text, read once each: a whole number stored as a float
    and the same number as text are one level."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self._text: dict[str, pd.Series] = {}

    def text(self, name: str) -> pd.Series:
        if name not in self._text:
            series = self.frame[name]
            mapping = {value: level_text(value) for value in series.dropna().unique()}
            self._text[name] = series.map(mapping)
        return self._text[name]

    def levels(self, name: str) -> list[str]:
        return sorted(self.text(name).dropna().astype(str).unique())


def _touches(columns: Collection[str], anchors: Collection[str]) -> bool:
    return any(c in anchors for c in columns)


def _move_together(frame: pd.DataFrame, first: str, second: str, rank_r_min: float) -> bool:
    """Whether two columns rise together (rank correlation of at least ``rank_r_min``). Two columns
    that only differ in size, such as a salary and a number of years, are almost always in one
    order without any relation, so their order says nothing about a contradiction."""
    pair = pd.DataFrame({c: numbers_of(frame[c]) for c in (first, second)}).dropna()
    if len(pair) < 3:
        return False
    r = pair[first].corr(pair[second], method="spearman")
    return bool(r == r and r >= rank_r_min)


def _dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _date_orders(
    frame: pd.DataFrame, columns: Sequence[str], anchors: Collection[str], a: _Ask
) -> list[dict[str, Any]]:
    parsed = {c: _dates(frame[c]) for c in sorted(columns)}
    found = []
    for first, second in combinations(parsed, 2):
        if not _touches((first, second), anchors):
            continue
        both = parsed[first].notna() & parsed[second].notna()
        rows = int(both.sum())
        later = int((parsed[first][both] > parsed[second][both]).sum())
        earlier = int((parsed[first][both] < parsed[second][both]).sum())
        rarer = min(later, earlier)
        if rows < a.min_rows or rarer == 0 or _share(rarer, rows) > a.violation_max:
            continue
        ordered = [first, second] if later < earlier else [second, first]
        found.append(_rule("date_order", ordered, {}, rows, rarer))
    return found


def _sums(
    frame: pd.DataFrame, columns: Sequence[str], anchors: Collection[str], a: _Ask
) -> list[dict[str, Any]]:
    names = sorted(columns)[: a.p.max_sum_columns]
    values = {c: numbers_of(frame[c]).to_numpy(dtype=float) for c in names}
    filled = {c: ~np.isnan(v) for c, v in values.items()}
    filled_rows = {c: int(f.sum()) for c, f in filled.items()}
    nonzero = {c: v != 0 for c, v in values.items()}
    limit = {c: a.sum_tolerance * np.abs(v) for c, v in values.items()}
    found = []
    for total in names:
        others = [c for c in names if c != total]
        for first, second in combinations(others, 2):
            if not _touches((total, first, second), anchors):
                continue
            if min(filled_rows[total], filled_rows[first], filled_rows[second]) < a.min_rows:
                continue  # the rows filled in all three are no more than those filled in one
            both = filled[total] & filled[first] & filled[second]
            rows = int(np.count_nonzero(both))
            if rows < a.min_rows or rows == 0:
                continue
            # the share of the rows filled in all three where a part is not zero
            if (
                np.count_nonzero(both & nonzero[first]) / rows < a.p.part_nonzero_min
                or np.count_nonzero(both & nonzero[second]) / rows < a.p.part_nonzero_min
            ):
                continue
            # over every row, then the rows filled in all three: a row missing in one column has a
            # gap that is not a number, which is never above a limit
            with np.errstate(invalid="ignore"):
                gap = values[first] + values[second]
                gap -= values[total]
                np.abs(gap, out=gap)
                broken = int(np.count_nonzero((gap > limit[total]) & both))
            if broken == 0 or _share(broken, rows) > a.violation_max:
                continue
            params = {"tolerance": a.sum_tolerance}
            found.append(_rule("sum_equals", [total, first, second], params, rows, broken))
    return found


def _band_limits(cols: _Cols, band: str, a: _Ask) -> list[list[Any]]:
    """``[level, highest value]`` for each band of an ordered column of number bands that has an
    upper end, and at least ``min_cell`` rows, as the years it allows once its holders started at
    ``start_age``."""
    if not 3 <= len(cols.levels(band)) <= a.p.max_gate_levels:
        return []
    labels = cols.text(band).dropna().astype(str)
    scale = read_scale(sorted(set(labels.unique())), p=a.p)
    if scale is None or scale.family != "interval":
        return []
    counts = labels.value_counts()
    return [
        [level, float(scale.uppers[level] - a.start_age)]
        for level in scale.order
        if scale.uppers[level] is not None
        and scale.uppers[level] - a.start_age >= 0
        and int(counts.get(level, 0)) >= a.min_cell
    ]


def _years_in_bands(
    cols: _Cols,
    years: Sequence[str],
    bands: Sequence[str],
    anchors: Collection[str],
    a: _Ask,
) -> list[dict[str, Any]]:
    found = []
    for band in sorted(bands):
        limits = _band_limits(cols, band, a)
        if not limits:
            continue
        limit_of = {level: top for level, top in limits}
        held = cols.text(band).map(limit_of)
        for column in sorted(years):
            if column == band or not _touches((column, band), anchors):
                continue
            numbers = numbers_of(cols.frame[column])
            judged = numbers.notna() & held.notna()
            rows = int(judged.sum())
            broken = int((judged & (numbers > held)).sum())
            if rows < a.min_rows or broken == 0 or _share(broken, rows) > a.violation_max:
                continue
            params = {"limits": limits, "start_age": a.start_age}
            found.append(_rule("conditional_max", [column, band], params, rows, broken))
    return found


def _not_asked(
    cols: _Cols, targets: Sequence[str], gates: Sequence[str], a: _Ask
) -> list[dict[str, Any]]:
    found = []
    for target in sorted(targets):
        filled = cols.frame[target].notna()
        for gate in sorted(gates):
            if gate == target or not 2 <= len(cols.levels(gate)) <= a.p.max_gate_levels:
                continue
            cells = cols.text(gate)
            per_level = filled.groupby(cells).agg(["sum", "size"])
            quiet = per_level[
                (per_level["size"] >= a.min_rows)
                & (per_level["sum"] <= a.gate_violation_max * per_level["size"])
            ]
            if quiet.empty:
                continue
            asked_not = sorted(str(level) for level in quiet.index)
            inside = cells.isin(asked_not)
            outside = cells.notna() & ~inside
            rows, broken = int(inside.sum()), int(filled[inside].sum())
            if (
                broken == 0
                or int(outside.sum()) < a.min_rows
                or filled[outside].mean() < a.p.gate_outside_filled_min
            ):
                continue
            found.append(_rule("not_asked", [gate, target], {"levels": asked_not}, rows, broken))
    return found


def _conditional_levels(
    cols: _Cols, targets: Sequence[str], gates: Sequence[str], a: _Ask
) -> list[dict[str, Any]]:
    found = []
    for target in sorted(targets):
        if not 2 <= len(cols.levels(target)) <= a.p.max_gate_levels:
            continue
        cells = cols.text(target)
        for gate in sorted(gates):
            if gate == target or not 2 <= len(cols.levels(gate)) <= a.p.max_gate_levels:
                continue
            table = pd.crosstab(cols.text(gate), cells)
            rows_of, top = table.sum(axis=1), table.max(axis=1)
            value_of = table.idxmax(axis=1)  # the first value of the sorted columns on a tie
            broken_of = rows_of - top
            grand, value_rows = int(rows_of.sum()), table.sum(axis=0)
            for level in rows_of.index:
                rows, broken = int(rows_of[level]), int(broken_of[level])
                if (
                    rows < a.min_rows
                    or broken == 0
                    or _share(broken, rows) > a.conditional_violation_max
                    or grand - rows < a.min_rows
                ):
                    continue
                value = value_of[level]
                elsewhere = (int(value_rows[value]) - int(table.loc[level, value])) / (grand - rows)
                if elsewhere > a.conditional_outside_max:
                    continue
                params = {"when": [str(level)], "allowed": [str(value)]}
                found.append(_rule("conditional_levels", [gate, target], params, rows, broken))
    return found


@dataclass(frozen=True)
class _Ask:
    """The numbers of a request."""

    min_cell: int
    min_rows: int
    violation_max: float
    gate_violation_max: float
    conditional_violation_max: float
    conditional_outside_max: float
    sum_tolerance: float
    start_age: int
    p: Params


def cross_rule_candidates(
    frame: pd.DataFrame,
    *,
    anchors: Sequence[str],
    mask_only: Sequence[str],
    dates: Sequence[str],
    numeric: Sequence[str],
    categorical: Sequence[str],
    years: Sequence[str],
    unit_groups: Mapping[str, Sequence[str]],
    min_cell: int,
    min_rows: int,
    violation_max: float,
    gate_violation_max: float,
    conditional_violation_max: float,
    conditional_outside_max: float,
    sum_tolerance: float,
    start_age: int,
    max_per_family: int,
    ordinal_max_levels: int | None = None,
    order_min_rank_r: float | None = None,
    p: Params | None = None,
) -> list[dict[str, Any]]:
    """The candidate rules of the table, sorted by family and then by how rarely the rule breaks;
    at most ``max_per_family`` of each family. The sizes of the search are those of ``p``."""
    p = p or Params()
    if ordinal_max_levels is None:
        ordinal_max_levels = p.ordinal_max_levels
    if order_min_rank_r is None:
        order_min_rank_r = p.cross_order_min_rank_r
    present = set(frame.columns)
    blind = set(mask_only)

    def seen(columns: Sequence[str]) -> list[str]:
        return [c for c in dict.fromkeys(columns) if c in present and c not in blind]

    ask = _Ask(
        min_cell=min_cell,
        min_rows=min_rows,
        violation_max=violation_max,
        gate_violation_max=gate_violation_max,
        conditional_violation_max=conditional_violation_max,
        conditional_outside_max=conditional_outside_max,
        sum_tolerance=sum_tolerance,
        start_age=start_age,
        p=p,
    )
    cols = _Cols(frame)
    anchored = set(anchors) & present
    groups = {u: seen(members) for u, members in unit_groups.items()}
    order = order_candidates(
        frame, {u: c for u, c in groups.items() if len(c) > 1}, min_cell, violation_max,
        ordinal_max_levels,
    )  # fmt: skip
    found = [
        _rule("not_greater", [c["lo"], c["hi"]], {}, c["rows"], c["violations"])
        for c in order
        if _touches((c["lo"], c["hi"]), anchored)
        and _move_together(frame, c["lo"], c["hi"], order_min_rank_r)
    ]
    found += _date_orders(frame, seen(dates), anchored, ask)
    found += _sums(frame, seen(numeric), anchored, ask)
    found += _years_in_bands(cols, seen(years), seen(categorical), anchored, ask)
    found += _not_asked(
        cols, [c for c in dict.fromkeys(anchors) if c in present], seen(categorical), ask
    )
    categorical_targets = [c for c in seen(categorical) if c in anchored]
    found += _conditional_levels(cols, categorical_targets, seen(categorical), ask)
    found.sort(
        key=lambda r: (
            r["family"],
            _share(r["violations"], r["rows"]),
            r["columns"],
            str(r["params"]),
        )
    )
    kept: list[dict[str, Any]] = []
    per_family: dict[str, int] = {}
    for rule in found:
        if per_family.get(rule["family"], 0) < max_per_family:
            per_family[rule["family"]] = per_family.get(rule["family"], 0) + 1
            kept.append(rule)
    return kept
