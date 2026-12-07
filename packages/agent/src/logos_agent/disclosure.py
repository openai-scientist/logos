"""The default disclosure check: no raw row of data reaches the model.

It is an allow-list of shapes, numbers and strings; a result passes only when it is built from
these parts, and anything else withholds the whole result:

- A *cell* is an object with an integer ``n`` (the rows behind it). Its other fields are summary
  statistics (``STATISTICS``, a number or null) or labels (``LABELS``, an allowed string).
- A *group* is an object whose keys are allowed strings and whose values are cells or groups.
- The top object may also hold summary statistics, allowed strings, lists of cells and lists of
  allowed strings, under keys that are allowed strings or fixed words.
- A string is allowed when it is a fixed word or one of ``allowed`` (the runtime passes the
  strings of the call's validated arguments and the words the tool declares).

So a number lives only in a cell or under a statistic's name, and free text (a CSV dump, a raw
value of a row) never passes.

A cell of fewer than ``min_cell`` rows (but at least one) keeps its ``n`` and its labels only: its
statistics are withheld, since the maximum of one row is that row's value. ``min_cell`` is the
data core's ``Params.min_cell`` (its ``small.is_small`` rule); this package does not import the
data core, so the caller passes it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .ports import Withheld

STATISTICS = frozenset(
    {
        "n", "count", "n_rows", "n_filled", "missing", "distinct", "positive", "negative",
        "share", "positive_share", "rate",
        "proportion", "mean", "sd", "se", "variance", "median", "min", "max", "q1", "q3", "iqr",
        "sum", "skew", "kurtosis", "estimate", "ci_low", "ci_high", "statistic", "df", "p_value",
    }
)  # fmt: skip
LABELS = frozenset({"level", "column", "group", "label"})

ROWS = "the result holds raw rows or values; return cells and summary statistics"


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return value is None or (isinstance(value, int | float) and not isinstance(value, bool))


def is_cell(node: Any) -> bool:
    return isinstance(node, Mapping) and _is_count(node.get("n"))


@dataclass(frozen=True)
class CellDisclosure:
    min_cell: int = 5

    def check(self, payload: Any, *, allowed: frozenset[str] = frozenset()) -> Any:
        words = allowed | STATISTICS | LABELS
        if is_cell(payload):
            return self._cell(payload, words)
        if not isinstance(payload, Mapping):
            raise Withheld(ROWS)
        return self._object(payload, words, top=True)

    def _object(self, node: Mapping[Any, Any], words: frozenset[str], *, top: bool) -> dict:
        """The checked object; a group (not ``top``) holds only cells and groups."""
        out: dict[str, Any] = {}
        for key, value in node.items():
            self._word(key, words)
            if is_cell(value):
                out[key] = self._cell(value, words)
            elif isinstance(value, Mapping):
                out[key] = self._object(value, words, top=False)
            elif not top:
                raise Withheld(ROWS)
            elif key in STATISTICS and _is_number(value):
                out[key] = value
            elif isinstance(value, str):
                out[key] = self._word(value, words)
            elif isinstance(value, bool) or value is None:
                out[key] = value
            elif isinstance(value, list | tuple):
                out[key] = self._list(value, words)
            else:
                raise Withheld(ROWS)
        return out

    def _list(self, items: list[Any] | tuple[Any, ...], words: frozenset[str]) -> list[Any]:
        if all(isinstance(item, str) for item in items):
            return [self._word(item, words) for item in items]
        if all(is_cell(item) for item in items):
            return [self._cell(item, words) for item in items]
        raise Withheld(ROWS)

    def _cell(self, cell: Mapping[Any, Any], words: frozenset[str]) -> dict[str, Any]:
        for key, value in cell.items():
            if key in STATISTICS and _is_number(value):
                continue
            if key in LABELS and isinstance(value, str):
                self._word(value, words)
                continue
            raise Withheld(ROWS)
        if 0 < cell["n"] < self.min_cell:
            return {k: v for k, v in cell.items() if k == "n" or k in LABELS}
        return dict(cell)

    def _word(self, text: Any, words: frozenset[str]) -> str:
        if not isinstance(text, str) or text not in words:
            raise Withheld(ROWS)
        return text
