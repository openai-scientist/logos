"""What every analysis shares: the table it reads, the kind of each column, its groups, and the
shape it gives back.

An analysis is ``{key, question, rows, draw, n, part, table, hidden, skipped, empty, notes}``.
``question`` is what a reader asks of it, ``rows`` the tidy numbers (one mark each), ``draw`` a way
to show them, ``table`` which table it read (``original``, ``clean`` or ``both``). Nothing is cut to
make it short. What is not shown is counted: ``hidden`` (groups of fewer than ``min_cell`` rows,
with how many rows and groups), ``skipped`` (columns it cannot read, each with why) and ``empty``
(why it has no row at all)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from logos_data.masks import dates_of

#: the groups a number of many values is cut into
GROUPS = 10
#: a number of at most this many values is read value by value
FEW_VALUES = 10
MISSING = "(missing)"
OTHER = "(small groups)"
SMALL = "groups of fewer than {least} rows are counted, not named: they could show one person"
#: the normal quantile of a 95% interval
Z = 1.959964
#: the shape of a text that is a date
DATE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}([-/.]\d{1,2})?|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
    r"([T ]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?\s*$"
)


def is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def kind_of(s: pd.Series, role: str | None = None) -> str:
    """``number``, ``category``, ``date``, ``text``, ``identifier``, ``constant`` or ``empty``: how
    an analysis reads the column. ``role``: the one given to it (``dictionary.ROLES``)."""
    held = s.dropna()
    if held.empty:
        return "empty"
    if held.nunique() == 1:
        return "constant"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if role == "identifier":
        return "identifier"
    if is_number(s):
        return "number"
    text = held.astype(str)
    look = text if len(text) <= 2000 else text.sample(2000, random_state=0)
    if look.map(lambda v: bool(DATE.match(v))).mean() >= 0.95:
        return "date"
    distinct = text.nunique() / len(text)
    words = look.str.count(r"\s+").add(1).mean()
    if words >= 4 and distinct > 0.5:
        return "text"
    if distinct > 0.95 and len(text) >= 20:
        return "identifier"
    return "category"


def period_of(when: pd.Series) -> str:
    """The calendar step that cuts the dates into a readable number of periods."""
    days = (when.max() - when.min()).days
    return "D" if days <= 62 else "W" if days <= 400 else "M" if days <= 365 * 12 else "Y"


@dataclass
class Groups:
    """The group of each row (``codes`` into ``names``, in the order a reader expects).
    ``small_rows`` and ``small_groups``: what is folded under ``OTHER``."""

    codes: np.ndarray
    names: list[str]
    small_rows: int = 0
    small_groups: int = 0

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.codes, minlength=len(self.names))


@dataclass
class Table:
    """The table as it came (``before``) and after the approved steps (``after``). Neither holds an
    outcome. ``roles``: the roles given to the columns."""

    before: pd.DataFrame
    after: pd.DataFrame
    min_cell: int
    roles: dict[str, str] = field(default_factory=dict)
    #: what was read otherwise than it came (``readable``), column by column
    changed: list[dict[str, Any]] = field(default_factory=list)
    #: whether the day comes first in a column's dates, where its meaning says it
    day_first: dict[str, bool] = field(default_factory=dict)

    def dates(self, column: str) -> pd.Series:
        s = self.after[column]
        if pd.api.types.is_datetime64_any_dtype(s):
            return s.dt.tz_localize(None) if s.dt.tz is not None else s
        return dates_of(s.astype("string"), self.day_first.get(column))

    @cached_property
    def kinds(self) -> dict[str, str]:
        return {str(c): kind_of(self.after[c], self.roles.get(str(c))) for c in self.after.columns}

    def of(self, *kinds: str) -> list[str]:
        return [c for c, k in self.kinds.items() if k in kinds]

    def left_out(self, *kinds: str) -> list[dict[str, str]]:
        """The columns an analysis of ``kinds`` does not read, each with why."""
        return [{"column": c, "why": f"read as {k}"} for c, k in self.kinds.items()
                if k not in kinds]  # fmt: skip

    @cached_property
    def groups(self) -> dict[str, Groups]:
        """The groups of each column that has some."""
        found = {}
        for c in self.of("number", "category", "date"):
            cells = self.dates(c) if self.kinds[c] == "date" else self.after[c]
            made = groups_of(cells, self.kinds[c], self.min_cell)
            if len(made.names) > 1:
                found[c] = made
        return found


def _coded(text: pd.Series, order: list[str], min_cell: int) -> Groups:
    counts = text.value_counts()
    small = {k for k, v in counts.items() if v < min_cell and k != MISSING}
    names = [n for n in order if n not in small]
    if small:
        text = text.where(~text.isin(list(small)), OTHER)
        names.append(OTHER)
    place = {n: i for i, n in enumerate(names)}
    rows = int(counts[list(small)].sum()) if small else 0
    return Groups(text.map(place).to_numpy(dtype=np.int64), names, rows, len(small))


def groups_of(s: pd.Series, kind: str, min_cell: int) -> Groups:
    """Cuts of equal size for a number of many values, named by the values they hold; each value of
    a number of few; each level of a category, the most common first; calendar periods of times."""
    if kind == "number" and s.nunique() > FEW_VALUES:
        x = s.astype(float)
        cut = pd.qcut(x, GROUPS, labels=False, duplicates="drop")
        ends = x.groupby(cut).agg(["min", "max"])
        named = {
            k: f"{v['min']:g}" if v["min"] == v["max"] else f"{v['min']:g} to {v['max']:g}"
            for k, v in ends.iterrows()
        }
        if len(set(named.values())) < len(named):
            named = {k: f"{v} ({int(k) + 1})" for k, v in named.items()}
        text, order = cut.map(named), list(named.values())
    elif kind == "number":
        values = sorted(s.dropna().unique())
        text, order = s.map({v: f"{v:g}" for v in values}), [f"{v:g}" for v in values]
    elif kind == "date":
        text = s.dt.to_period(period_of(s)).astype("string").where(s.notna())
        order = sorted(text.dropna().unique())
    else:
        text = s.astype("string")
        order = list(text.value_counts().index)
    if text.isna().any():
        order = [*order, MISSING]
    return _coded(text.astype("string").fillna(MISSING), [str(x) for x in order], min_cell)


def parts_of(n: int, min_cell: int, most: int = 20) -> np.ndarray:
    """The part of each row, from 1, in file order: equal cuts, each of enough rows to read."""
    parts = int(np.clip(n // (20 * max(min_cell, 1)), 2, most))
    return np.minimum(np.arange(n) * parts // max(n, 1), parts - 1) + 1


def readable(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """The frame as every analysis can read it, and what that changed, column by column: an
    infinite number is read as empty (no mean or fit holds one), a cell holding a list, a dict or
    a set is read as its text."""
    out, changed = frame.copy(), []
    for c in frame.columns:
        x = frame[c]
        if pd.api.types.is_float_dtype(x.dtype):
            infinite = np.isinf(x.to_numpy(dtype=float, na_value=np.nan))
            if infinite.any():
                out[c] = x.mask(infinite)
                changed.append({"column": str(c), "infinite_read_as_empty": int(infinite.sum())})
        elif x.dtype == object:
            nested = x.map(lambda v: isinstance(v, (list, dict, set, tuple)))
            if nested.any():
                out[c] = x.map(lambda v: str(v) if isinstance(v, (list, dict, set, tuple)) else v)
                changed.append({"column": str(c), "lists_read_as_text": int(nested.sum())})
    return out, changed


def failed(key: str, question: str, error: BaseException) -> dict[str, Any]:
    """The analysis ``key`` that could not be made: no rows, and why. The others are made."""
    why = f"could not be made: {type(error).__name__}: {error}"[:500]
    return analysis(key, question, [], {"kind": "table"}, 0, empty=why, notes=[why], failed=why)


def num(value: Any, places: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    return round(value, places) if np.isfinite(value) else None


def hid(
    rows: int, groups: int, least: int, by_column: dict[str, dict[str, int]] | None = None
) -> dict[str, Any]:
    """What was held back. ``by_column``: the same for each column, so the shown counts and the
    hidden ones add up to the rows of each."""
    made = {"rows": int(rows), "groups": int(groups), "why": SMALL.format(least=least)}
    if by_column:
        made["by_column"] = by_column
    return made


def protect(counts: Any, least: int, open_: Any = None) -> np.ndarray:
    """Which counts of one whole (the groups of a column, the bins of a histogram) are held back:
    those of 1 to ``least`` - 1 rows, and only those. Someone set on it may still work one out
    from the total less the shown counts: that is accepted, the aim is that no small group is
    named, not that none can be worked out (spec 4). ``open_``: counts shown whatever their size
    (the empty cells)."""
    counts = np.asarray(counts, dtype=float)
    hide = (counts > 0) & (counts < least)
    if open_ is not None:
        hide &= ~np.asarray(open_, dtype=bool)
    return hide


def protect_table(table: Any, least: int, weak: Any = None) -> np.ndarray:
    """``protect`` for a cross table. ``weak``: the cells held back, when more than their count
    makes them so."""
    table = np.asarray(table, dtype=float)
    return (table > 0) & (table < least) if weak is None else np.array(weak, dtype=bool)


def analysis(
    key: str,
    question: str,
    rows: list[dict[str, Any]],
    draw: dict[str, Any],
    n: int,
    *,
    table: str = "clean",
    part: str = "all",
    hidden: dict[str, Any] | None = None,
    skipped: list[dict[str, str]] | None = None,
    empty: str | None = None,
    notes: list[str] | None = None,
    **more: Any,
) -> dict[str, Any]:
    return {
        "key": key,
        "question": question,
        "rows": rows,
        "draw": draw,
        "n": int(n),
        "part": part,
        "table": table,
        "hidden": hidden if hidden and (hidden["rows"] or hidden["groups"]) else None,
        "skipped": skipped or [],
        "empty": None if rows else empty or "the table holds no column of the kind this reads",
        "notes": notes or [],
        **more,
    }


def cramers_v(table: np.ndarray) -> float:
    """Cramér's V with Bergsma's bias correction (2013) of a table of counts."""
    table = table[table.sum(1) > 0][:, table.sum(0) > 0].astype(float)
    n = table.sum()
    r, k = table.shape
    if n < 2 or r < 2 or k < 2:
        return 0.0
    expected = np.outer(table.sum(1), table.sum(0)) / n
    phi2 = max(0.0, ((table - expected) ** 2 / expected).sum() / n - (k - 1) * (r - 1) / (n - 1))
    least = min(r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)) - 1
    return float(min(1.0, np.sqrt(phi2 / least))) if least > 0 else 0.0


def ratio(codes: np.ndarray, size: int, x: np.ndarray) -> float:
    """The correlation ratio of ``x`` across groups, corrected for the number of groups (Kelley's
    epsilon): 0 when the groups say nothing of it, 1 when they settle it."""
    held = np.isfinite(x)
    codes, x = codes[held], x[held]
    n = len(x)
    if n < 3:
        return 0.0
    sizes = np.bincount(codes, minlength=size)
    k = int((sizes > 0).sum())
    total = float(((x - x.mean()) ** 2).sum())
    if n <= k or k < 2 or total == 0:
        return 0.0
    means = np.bincount(codes, weights=x, minlength=size) / np.maximum(sizes, 1)
    inside = float(((x - means[codes]) ** 2).sum())
    return float(np.sqrt(max(0.0, 1 - (inside / (n - k)) / (total / (n - 1)))))
