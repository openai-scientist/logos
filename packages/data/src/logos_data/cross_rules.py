"""Rules between columns that the table itself suggests, found by code so that no model has to
notice them. A candidate is a rule that almost every row obeys and a few rows break; a rule that no
row breaks is no contradiction and a rule that many rows break is no rule. The caller decides what
each candidate is worth: nothing here changes a value.

Six families, each with the columns it ties together (``columns``) and its parameters, as the check
kinds of a data dictionary take them:

- ``not_greater``: two numeric columns with one unit, or alike by name (``alike_pairs``), that
  rise together and are almost always in one order (found by ``order_candidates``);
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

import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from logos_data.checks import level_text, order_candidates
from logos_data.harmonise import numbers_of
from logos_data.masks import dates_of
from logos_data.params import Params
from logos_data.scales import read_scale

#: The thresholds of the rule search are fields of ``Params``, carried in each request
#: (``_RequestLimits``).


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
        self._codes: dict[str, tuple[np.ndarray, list[str]]] = {}

    def text(self, name: str) -> pd.Series:
        if name not in self._text:
            series = self.frame[name]
            mapping = {value: level_text(value) for value in series.dropna().unique()}
            self._text[name] = series.map(mapping)
        return self._text[name]

    def levels(self, name: str) -> list[str]:
        return self.codes(name)[1]

    def codes(self, name: str) -> tuple[np.ndarray, list[str]]:
        """The place of each cell's level among the sorted levels (-1 for an empty cell), and the
        levels: counting pairs of columns by number is what keeps a table of many columns quick."""
        if name not in self._codes:
            codes, levels = pd.factorize(self.text(name).astype(object), sort=True)
            self._codes[name] = codes, [str(level) for level in levels]
        return self._codes[name]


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


_WORD = re.compile(r"[^\W\d_]{3,}")  # letters of any language
#: rows a pair of columns is first read on; only a pair that may hold is read on every row
_FIRST_READ = 5_000


def _name_words(column: str) -> set[str]:
    # an accent written as a mark of its own would cut its word in two
    column = unicodedata.normalize("NFC", column)
    return set(_WORD.findall(re.sub(r"([a-z])([A-Z])", r"\1 \2", column).lower()))


def alike_pairs(frame: pd.DataFrame, columns: Sequence[str], p: Params) -> dict[str, list[str]]:
    """Pairs of numeric columns that may be two readings of one thing (a part and its whole, a
    lowest and a highest), as groups for ``not_greater``: their names share a word, they rise
    together, their ranges overlap, and one is almost never above the other. No unit is declared
    for most tables, and two columns with nothing in common are often in one order by size alone."""
    named = {c: words for c in columns[: p.max_columns] if (words := _name_words(c))}
    pairs = [(a, b) for a, b in combinations(named, 2) if named[a] & named[b]]
    if not pairs:
        return {}
    wide = list(dict.fromkeys(c for pair in pairs for c in pair))
    rows = frame if len(frame) <= _FIRST_READ else frame.sample(_FIRST_READ, random_state=0)
    read = pd.DataFrame({c: numbers_of(rows[c]) for c in wide})
    rank = read.corr("spearman")
    low, high = read.quantile(0.1), read.quantile(0.9)
    out: dict[str, list[str]] = {}
    for a, b in pairs:
        if not rank.at[a, b] >= p.cross_order_min_rank_r:
            continue
        both = read[[a, b]].dropna()
        above, below = (both[a] > both[b]).mean(), (both[a] < both[b]).mean()
        small, large = (a, b) if above < below else (b, a)
        # twice the bar: the first read is of some rows, and every row is counted after
        if min(above, below) <= 2 * p.cross_order_violation_max and high[small] > low[large]:
            out[f"{a}|{b}"] = [a, b]
    return out


def _date_orders(
    frame: pd.DataFrame, columns: Sequence[str], anchors: Collection[str], a: _RequestLimits
) -> list[dict[str, Any]]:
    parsed = {c: dates_of(frame[c]) for c in sorted(columns)}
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
    frame: pd.DataFrame, columns: Sequence[str], anchors: Collection[str], a: _RequestLimits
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


def _band_limits(cols: _Cols, band: str, a: _RequestLimits) -> list[list[Any]]:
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
    a: _RequestLimits,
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
    cols: _Cols, targets: Sequence[str], gates: Sequence[str], a: _RequestLimits
) -> list[dict[str, Any]]:
    found = []
    for target in sorted(targets):
        filled = cols.frame[target].notna().to_numpy()
        if filled.all() and a.gate_violation_max < 1:
            continue  # a column with no empty cell is empty at no level
        for gate in sorted(gates):
            if gate == target or not 2 <= len(cols.levels(gate)) <= a.p.max_gate_levels:
                continue
            cells, levels = cols.codes(gate)
            held = cells >= 0
            size = np.bincount(cells[held], minlength=len(levels))
            full = np.bincount(cells[held & filled], minlength=len(levels))
            quiet = (size >= a.min_rows) & (full <= a.gate_violation_max * size)
            if not quiet.any():
                continue
            asked_not = [level for level, is_quiet in zip(levels, quiet, strict=True) if is_quiet]
            rows, broken = int(size[quiet].sum()), int(full[quiet].sum())
            asked, answered = int(size[~quiet].sum()), int(full[~quiet].sum())
            if (
                broken == 0
                or asked < a.min_rows
                or _share(answered, asked) < a.p.gate_outside_filled_min
            ):
                continue
            found.append(_rule("not_asked", [gate, target], {"levels": asked_not}, rows, broken))
    return found


def _conditional_levels(
    cols: _Cols, targets: Sequence[str], gates: Sequence[str], a: _RequestLimits
) -> list[dict[str, Any]]:
    found = []
    for target in sorted(targets):
        if not 2 <= len(cols.levels(target)) <= a.p.max_gate_levels:
            continue
        cells, values = cols.codes(target)
        for gate in sorted(gates):
            if gate == target or not 2 <= len(cols.levels(gate)) <= a.p.max_gate_levels:
                continue
            gate_cells, gate_levels = cols.codes(gate)
            both = (gate_cells >= 0) & (cells >= 0)
            table = np.bincount(
                gate_cells[both] * len(values) + cells[both],
                minlength=len(gate_levels) * len(values),
            ).reshape(len(gate_levels), len(values))
            value_rows, grand = table.sum(axis=0), int(table.sum())
            for level, counts in zip(gate_levels, table, strict=True):
                at = int(counts.argmax())  # the first value of the sorted levels on a tie
                rows = int(counts.sum())
                broken = rows - int(counts[at])
                if (
                    rows < a.min_rows
                    or broken == 0
                    or _share(broken, rows) > a.conditional_violation_max
                    or grand - rows < a.min_rows
                ):
                    continue
                elsewhere = (int(value_rows[at]) - int(counts[at])) / (grand - rows)
                if elsewhere > a.conditional_outside_max:
                    continue
                value = values[at]
                params = {"when": [str(level)], "allowed": [str(value)]}
                found.append(_rule("conditional_levels", [gate, target], params, rows, broken))
    return found


@dataclass(frozen=True)
class _RequestLimits:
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
    at most ``max_per_family`` of each family, each saying how many its family holds
    (``of_family``). The sizes of the search are those of ``p``."""
    p = p or Params()
    if ordinal_max_levels is None:
        ordinal_max_levels = p.ordinal_max_levels
    if order_min_rank_r is None:
        order_min_rank_r = p.cross_order_min_rank_r
    present = set(frame.columns)
    blind = set(mask_only)

    def seen(columns: Sequence[str]) -> list[str]:
        return [c for c in dict.fromkeys(columns) if c in present and c not in blind]

    ask = _RequestLimits(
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
        frame, {u: c for u, c in groups.items() if len(c) > 1}, min_cell,
        min(violation_max, p.cross_order_violation_max),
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
    of: dict[str, list[dict[str, Any]]] = {}
    for rule in found:
        of.setdefault(rule["family"], []).append(rule)
    return [
        {**rule, "of_family": len(rules)}
        for rules in of.values()
        for rule in rules[:max_per_family]
    ]
