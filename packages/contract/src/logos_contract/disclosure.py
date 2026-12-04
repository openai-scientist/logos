"""The S3 rule, in one place: a released value that is a count of table rows, or a statistic
computed on fewer than ``min_cell`` rows, is refused.

The rule decides by what a value is, not by one key. A value is a count of rows when it sits under
a key that names one (``count``, ``n``, ``n_used``, ``support``, ...), or is a cell of a frequency
table (a mapping under a key such as ``level_counts``, or ``counts`` beside a named column) or of
a cell table (rows of counts). A statistic over many rows is no small cell: an estimate
whose ``n_used`` is 400 passes. A categorical level with fewer than ``min_cell`` rows is a small
cell; a measured numeric column has no levels to count.

A finding names where the value was found (path and column) and never the count or the level: a
level with few rows is itself the small cell, so a level is not named outside the data
environment. The engine (every artifact a stage publishes), the tables package
and the runner (the wire) all call this module; none keeps a copy.

A table rendered as CSV or a markdown table is read back into rows and checked by the same rule,
so a small cell cannot leave in a render that the data it came from would not have passed."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: The one default of ``min_cell``; every request, setting and check takes its value from it.
DEFAULT_MIN_CELL = 5
#: A numeric column with more distinct values than this is a measurement, and has no levels.
MAX_LEVELS = 20
#: Keys whose integer value is a number of table rows.
COUNT_KEYS = frozenset(
    {"count", "n", "n_used", "n_rows", "n_valid", "n_missing", "n_zero", "n_zero_of", "support"}
)
#: A key with one of these endings holds a frequency table: its values are counts of the levels
#: it is keyed by. A bare ``counts`` is too generic (tallies of nodes or studies use it), so it is
#: a frequency table only where a column is named in the enclosing mapping.
_TALLY_ENDINGS = ("_counts", "frequencies", "crosstab", "contingency")
_BARE = "counts"
_COLUMN_KEYS = ("column", "variable", "name")


@dataclass(frozen=True)
class Finding:
    """A released value the rule refuses. ``rule`` is ``small_count`` (a count under a key that
    names one) or ``small_cell`` (a cell of a frequency or cell table) or ``small_level`` (a
    categorical level). A cell's own key is the level, so ``path`` shows ``*`` in its place."""

    path: str
    rule: str
    column: str | None = None

    def describe(self, min_cell: int) -> str:
        where = self.path
        if self.column is not None:
            where += f", column `{self.column}`"
        return f"{where} has fewer than {min_cell} rows"


def is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_small(value: Any, min_cell: int) -> bool:
    """Whether ``value`` is a count between 1 and ``min_cell - 1``: the one test of a small cell,
    which every suppression of a count in the workspace asks."""
    return is_count(value) and 0 < value < min_cell


def zero_count_shown(n_zero: Any, n_of: Any, min_cell: int) -> int | None:
    """``n_zero`` zero cells among ``n_of`` rows as a reader may see it: None when the count, or
    what is left of the rows it is counted among, is between 1 and ``min_cell - 1``, or when
    either is no count; the one the rows left would give back is as small as the count itself."""
    if not is_count(n_zero) or not is_count(n_of) or n_zero > n_of:
        return None
    return None if is_small(n_zero, min_cell) or is_small(n_of - n_zero, min_cell) else n_zero


def binary_ones_small(
    mean: Any, low: Any, high: Any, n: Any, min_cell: int, distinct: Any = None
) -> bool:
    """Whether the mean of a two-valued column over ``n`` cells names a count between 1 and
    ``min_cell - 1``: the cells at the high value are ``(mean - low) / (high - low) * n``, and the
    others are what is left. With ``distinct`` the column must hold two values; without it only a
    column that runs from 0 to 1 is taken for one, and another with the same extremes is hidden
    by the same test, which only withholds a mean."""
    if not all(isinstance(x, int | float) and not isinstance(x, bool) for x in (mean, low, high)):
        return False
    if not is_count(n) or high <= low:
        return False
    if distinct is None and (low != 0 or high != 1):
        return False
    if distinct is not None and distinct != 2:
        return False
    ones = round((mean - low) / (high - low) * n)
    return is_small(ones, min_cell) or is_small(n - ones, min_cell)


def _is_matrix(value: Any) -> bool:
    """Rows of counts: a non-empty list whose items are lists of integers."""
    return (
        isinstance(value, list | tuple)
        and bool(value)
        and all(isinstance(r, list | tuple) and r and all(is_count(c) for c in r) for r in value)
    )


def _named(node: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        found = node.get(key)
        if isinstance(found, str | int) and not isinstance(found, bool):
            return str(found)
    return None


def _walk(obj: Any, min_cell: int) -> tuple[Any, list[Finding]]:
    """``obj`` with each small cell replaced by None, and a finding for each one."""
    found: list[Finding] = []

    def walk(node: Any, path: str, tally: bool, column: str | None) -> Any:
        if isinstance(node, Mapping):
            here_column = _named(node, _COLUMN_KEYS) or column
            clean: dict[Any, Any] = {}
            for key, value in node.items():
                name = str(key)
                counts = name in COUNT_KEYS
                shown = name if counts or not tally else "*"
                where = f"{path}.{shown}" if path else shown
                if is_small(value, min_cell) and (counts or tally):
                    found.append(
                        Finding(where, "small_count" if counts else "small_cell", here_column)
                    )
                    clean[key] = None
                elif not is_count(value):
                    low = name.lower()
                    opens = (
                        tally
                        or low.endswith(_TALLY_ENDINGS)
                        or (low == _BARE and here_column is not None)
                        or _is_matrix(value)  # a cell table: rows of counts, whatever its key
                    )
                    clean[key] = walk(value, where, opens, here_column)
                else:
                    clean[key] = value
            return clean
        if isinstance(node, list | tuple):
            items: list[Any] = []
            for i, value in enumerate(node):
                where = f"{path}[{i}]"
                if tally and is_small(value, min_cell):
                    found.append(Finding(where, "small_cell", column))
                    items.append(None)
                elif not is_count(value):
                    items.append(walk(value, where, tally, column))
                else:
                    items.append(value)
            return items
        return node

    return walk(obj, "", False, None), found


def small_cells(obj: Any, min_cell: int) -> list[Finding]:
    """Every value of ``obj`` that is a count of rows, or a cell of a frequency or cell table,
    between 1 and ``min_cell - 1``. A tally that is not a number of rows takes its own key where
    it is computed, so no label inside the artifact exempts a count."""
    return _walk(obj, min_cell)[1]


def small_level(
    column: str,
    counts: Mapping[Any, int],
    min_cell: int,
    *,
    numeric: bool = False,
    measured: bool = False,
) -> Finding | None:
    """A finding when a level of a categorical ``column`` has fewer than ``min_cell`` rows, else
    None. ``counts`` maps each level to its number of rows. A column whose every value is a
    number and that has more than ``MAX_LEVELS`` distinct values is a measurement (``numeric``):
    it has no levels to count. So is a numeric column the dataset recorded as a measurement
    (``measured``), whatever its count of distinct values."""
    if numeric and (measured or len(counts) > MAX_LEVELS):
        return None
    for level, n in counts.items():
        if n < min_cell:
            return Finding(column, "small_level", column)
    return None


def _number(text: str) -> Any:
    stripped = text.strip().replace(",", "")
    return int(stripped) if re.fullmatch(r"\d{1,15}", stripped) else text


def _csv_table(data: bytes) -> list[list[str]]:
    """The non-empty rows of a CSV, header first."""
    reader = csv.reader(io.StringIO(data.decode("utf-8", errors="replace")))
    return [row for row in reader if row]


def _csv_rows(table: list[list[str]]) -> list[dict[str, Any]]:
    header = [h.strip().lower() for h in table[0]] if table else []
    return [{h: _number(v) for h, v in zip(header, row, strict=False) if v} for row in table[1:]]


def _markdown_table(data: bytes) -> list[tuple[int, dict[str, Any]]]:
    """Each data row of each markdown table as (its line number, its cells by header)."""
    rows: list[tuple[int, dict[str, Any]]] = []
    header: list[str] | None = None
    for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines()):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|"):
            header = None
        elif header is None:
            header = [c.strip("*` ").lower() for c in cells]
        elif not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            row = {h: _number(c.strip("*` ")) for h, c in zip(header, cells, strict=False)}
            rows.append((number, row))
    return rows


_ROW = re.compile(r"^\[(\d+)\]")


def _bins(found: list[Finding]) -> set[int]:
    """The rows of a table render that hold a small cell (a row is the bin)."""
    return {int(m.group(1)) for f in found if (m := _ROW.match(f.path))}


@dataclass(frozen=True)
class Disclosed:
    """An artifact as it may be published. ``data`` is the bytes with every small cell blanked (a
    value of JSON) or dropped (a row of a CSV or markdown table); ``withheld`` says where, so the
    rest is handed over and the part is marked. ``unchecked`` is the reason the bytes could not be
    read against the rule: they are handed over marked, not held back."""

    data: bytes
    withheld: tuple[Finding, ...] = ()
    unchecked: str | None = None

    def notes(self, min_cell: int) -> dict[str, Any]:
        """What the published artifact's metadata says of it: nothing when it passed whole."""
        if not self.withheld and self.unchecked is None:
            return {}
        return {
            "disclosure": {
                "min_cell": min_cell,
                "withheld": [
                    {
                        "path": f.path,
                        "rule": f.rule,
                        "column": f.column,
                        "reason": f.describe(min_cell),
                    }
                    for f in self.withheld[:_MAX_NAMED_NOTES]
                ],
                "n_withheld": len(self.withheld),
                "unchecked": self.unchecked,
            }
        }


_MAX_NAMED_NOTES = 200


def disclose(data: bytes, media_type: str, min_cell: int) -> Disclosed:
    """``data`` as it may be published: only the cells and bins the rule refuses are taken out.
    JSON is read as data; a CSV or markdown table is read back into rows and held to the same
    rule. A type this cannot read (or bytes that do not parse) is marked unchecked."""
    try:
        if media_type == "application/json":
            clean, found = _walk(json.loads(data), min_cell)
            if not found:
                return Disclosed(data)
            return Disclosed(json.dumps(clean, ensure_ascii=False).encode(), tuple(found))
        if media_type == "text/csv":
            table = _csv_table(data)
            found = small_cells(_csv_rows(table), min_cell)
            if not found:
                return Disclosed(data)
            drop = _bins(found)
            kept = [row for i, row in enumerate(table) if i == 0 or i - 1 not in drop]
            out = io.StringIO()
            csv.writer(out, lineterminator="\n").writerows(kept)
            return Disclosed(out.getvalue().encode(), tuple(found))
        if media_type == "text/markdown":
            parsed = _markdown_table(data)
            found = small_cells([row for _, row in parsed], min_cell)
            if not found:
                return Disclosed(data)
            drop_lines = {parsed[i][0] for i in _bins(found)}
            lines = data.decode("utf-8", errors="replace").splitlines()
            kept_lines = [line for n, line in enumerate(lines) if n not in drop_lines]
            return Disclosed("\n".join(kept_lines).encode(), tuple(found))
    except ValueError:
        return Disclosed(data, unchecked=f"the {media_type} bytes could not be read")
    return Disclosed(data, unchecked=f"{media_type} is not read against the rule")
