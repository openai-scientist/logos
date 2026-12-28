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
environment."""


from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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


