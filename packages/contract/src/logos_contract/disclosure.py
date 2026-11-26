"""The S3 rule, in one place: a released value that is a count of table rows, or a statistic
computed on fewer than ``min_cell`` rows, is refused.

The rule decides by what a value is, not by one key. A value is a count of rows when it sits under
a key that names one (``count``, ``n``, ``n_used``, ``support``, ...), or is a cell of a frequency
or cell table (a mapping or list under a key such as ``counts`` or ``cells``, whose cells are the
counts of the levels it is keyed by). A statistic over many rows is no small cell: an estimate
whose ``n_used`` is 400 passes. A categorical level with fewer than ``min_cell`` rows is a small
cell; a measured numeric column has no levels to count.

A finding names where the value was found (path, column, level) and never the count, which is the
very number the rule withholds. The engine (every artifact a stage publishes), the tables package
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
COUNT_KEYS = frozenset({"count", "n", "n_used", "n_rows", "n_valid", "n_missing", "support"})
#: A key with one of these endings holds a frequency or cell table: its cells are counts.
_TALLY_ENDINGS = ("counts", "frequencies", "cells", "crosstab", "contingency")
_LEVEL_KEYS = ("level", "value", "label")
_COLUMN_KEYS = ("column", "variable", "name")
_MAX_NAMED = 5


@dataclass(frozen=True)
class Finding:
    """A released value the rule refuses. ``rule`` is ``small_count`` (a count under a key that
    names one) or ``small_cell`` (a cell of a frequency or cell table) or ``small_level`` (a
    categorical level)."""

    path: str
    rule: str
    column: str | None = None
    level: str | None = None

    def describe(self, min_cell: int) -> str:
        where = self.path
        if self.column is not None:
            where += f", column `{self.column}`"
        if self.level is not None:
            where += f", level `{self.level}`"
        return f"{where} has fewer than {min_cell} rows"


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _small(value: Any, min_cell: int) -> bool:
    return _is_count(value) and 0 < value < min_cell


def _named(node: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        found = node.get(key)
        if isinstance(found, str | int) and not isinstance(found, bool):
            return str(found)
    return None


def small_cells(obj: Any, min_cell: int) -> list[Finding]:
    """Every value of ``obj`` that is a count of rows, or a cell of a frequency or cell table,
    between 1 and ``min_cell - 1``. A tally that is not a number of rows takes its own key where
    it is computed, so no label inside the artifact exempts a count."""
    found: list[Finding] = []

    def walk(node: Any, path: str, tally: bool, column: str | None, level: str | None) -> None:
        if isinstance(node, Mapping):
            here_column = _named(node, _COLUMN_KEYS) or column
            here_level = _named(node, _LEVEL_KEYS) or level
            for key, value in node.items():
                name = str(key)
                where = f"{path}.{name}" if path else name
                counts = name in COUNT_KEYS
                if _small(value, min_cell) and (counts or tally):
                    found.append(
                        Finding(
                            where,
                            "small_count" if counts else "small_cell",
                            here_column,
                            here_level if counts else name,
                        )
                    )
                elif not _is_count(value):
                    opens = tally or name.lower().endswith(_TALLY_ENDINGS)
                    inner = name if tally else (None if opens else here_level)
                    walk(value, where, opens, here_column, inner)
        elif isinstance(node, list | tuple):
            for i, value in enumerate(node):
                where = f"{path}[{i}]"
                if tally and _small(value, min_cell):
                    found.append(Finding(where, "small_cell", column, level))
                elif not _is_count(value):
                    walk(value, where, tally, column, level)

    walk(obj, "", False, None, None)
    return found


def small_level(
    column: str, counts: Mapping[Any, int], min_cell: int, *, numeric: bool = False
) -> Finding | None:
    """The level of a categorical ``column`` with fewer than ``min_cell`` rows, or ``None``.
    ``counts`` maps each level to its number of rows. A column whose every value is a number and
    that has more than ``MAX_LEVELS`` distinct values is a measurement (``numeric``): it has no
    levels to count."""
    if numeric and len(counts) > MAX_LEVELS:
        return None
    for level, n in counts.items():
        if n < min_cell:
            return Finding(f"{column}[{level}]", "small_level", column, str(level))
    return None


def _number(text: str) -> Any:
    stripped = text.strip().replace(",", "")
    return int(stripped) if re.fullmatch(r"\d{1,15}", stripped) else text


def _csv_rows(data: bytes) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8", errors="replace")))
    return [
        {str(k).strip().lower(): _number(v) for k, v in row.items() if k is not None and v}
        for row in reader
    ]


def _markdown_rows(data: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    header: list[str] | None = None
    for line in data.decode("utf-8", errors="replace").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|"):
            header = None
        elif header is None:
            header = [c.strip("*` ").lower() for c in cells]
        elif not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            rows.append({h: _number(c.strip("*` ")) for h, c in zip(header, cells, strict=False)})
    return rows


def disclosure_problem(data: bytes, media_type: str, min_cell: int) -> str | None:
    """Why the bytes of an artifact may not be published, or ``None``. JSON is read as data; a CSV
    or markdown table is read back into rows and held to the same rule. Any other type holds no
    count a reader could pick out."""
    try:
        if media_type == "application/json":
            body: Any = json.loads(data)
        elif media_type == "text/csv":
            body = _csv_rows(data)
        elif media_type == "text/markdown":
            body = _markdown_rows(data)
        else:
            return None
    except ValueError:
        return None
    found = small_cells(body, min_cell)
    if not found:
        return None
    shown = "; ".join(f.describe(min_cell) for f in found[:_MAX_NAMED])
    more = f" and {len(found) - _MAX_NAMED} more" if len(found) > _MAX_NAMED else ""
    return f"S3: {shown}{more}"
