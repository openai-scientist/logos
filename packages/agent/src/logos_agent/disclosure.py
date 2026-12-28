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

#: how far a column's furthest value lies from its median, in widths of the middle half: that a
#: value is far, never the value nor its row
FURTHEST = "middle_halves_from_median"
STATISTICS = frozenset(
    {
        "n", "count", "n_rows", "n_filled", "missing", "distinct", "positive", "negative",
        "share", "positive_share", "rate",
        "proportion", "mean", "sd", "se", "variance", "median", "min", "max", "q1", "q3", "iqr",
        "sum", "skew", "kurtosis", "estimate", "ci_low", "ci_high", "statistic", "df", "p_value",
        FURTHEST,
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
    min_cell: int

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


@dataclass(frozen=True)
class OpenDisclosure:
    """The disclosure of a Workspace whose data the model may see (its dataset's classification
    allows it): every result reaches the model as it is. What it saw is recorded, call by call,
    in the exposure ledger; what leaves the Workspace is checked at the exit, not here."""

    def check(self, payload: Any, *, allowed: frozenset[str] = frozenset()) -> Any:
        return payload


# --- the disclosure of the sandbox's code (exec): field by field ---------------------------------

EXTREMES = frozenset({"min", "max"})  # one row's value each
EXEC_STATISTICS = STATISTICS - EXTREMES - {FURTHEST}
WITHHELD_KEY = "withheld"  # a field that broke a rule comes back as {"withheld": reason_code}


@dataclass(frozen=True)
class Rule:
    """One rule of the disclosure of code output: its code, why it holds, and how to print the
    same thing safely. None of them holds a value of the output."""

    code: str
    reason: str
    safe_alternative: str


def _rows(value: Any) -> bool:
    """A non-empty list that is neither cells nor strings: rows or raw values."""
    return (
        isinstance(value, list | tuple)
        and bool(value)
        and not all(is_cell(v) for v in value)
        and not all(isinstance(v, str) for v in value)
    )


NO_JSON = "no_json_object"
RAW_STRING = "raw_string"
RAW_ROWS = "rows"
EXTREME = "extreme_value"
SMALL_CELL = "small_cell"
UNNAMED = "unnamed_number"


@dataclass(frozen=True)
class ExecDisclosure:
    """What code in the sandbox may print, checked on each leaf field of its last JSON line: a
    field that breaks a rule is replaced by ``{"withheld": reason_code}`` and the safe fields still
    pass. ``min_cell`` is the fewest rows a cell may have (``Params.min_cell``). ``open``: the
    Workspace's data may reach the model, so the output comes back as printed and no rule holds
    a field back (each run is still recorded)."""

    min_cell: int
    open: bool = False

    @property
    def rules(self) -> dict[str, Rule]:
        rules = [
            Rule(
                NO_JSON,
                "output without one JSON object on its last line",
                "print one JSON object on the last line with counts, shares and summary statistics",
            ),
            Rule(
                RAW_ROWS,
                "rows or raw values in a list (such as head or tail)",
                "print counts or summary statistics instead of rows; never head or tail",
            ),
            Rule(
                RAW_STRING,
                "a string that is not a column name, a statistic name or a word quoted in the "
                "command (a cell's raw value, a rare value)",
                "name groups by column names or by words quoted in your command, and print "
                "counts per level instead of the values",
            ),
            Rule(
                EXTREME,
                f"{' or '.join(sorted(EXTREMES))} (each is one row's value)",
                "print quantiles (q1, median, q3) instead of min/max",
            ),
            Rule(
                SMALL_CELL,
                f"a cell or level of fewer than min_cell = {self.min_cell} rows",
                "print counts per level with levels under min_cell merged into one level",
            ),
            Rule(
                UNNAMED,
                "a number that is not under a statistic name",
                "put each number under a statistic name inside a cell, such as {'n': rows, "
                "'mean': ...}",
            ),
        ]
        return {r.code: r for r in rules}

    def policy(self) -> str:
        """The rules as the tool's description states them, made from the rules themselves."""
        if self.open:
            return (
                "Output of the command: in this Workspace you may see the data. Print what you "
                "need (rows, values, counts, errors); the output comes back as printed, a JSON "
                "object on the last line or else the text. Each run is recorded with what it "
                "showed."
            )
        names = ", ".join(sorted(EXEC_STATISTICS))
        never = "; ".join(r.reason for r in self.rules.values())
        return (
            "Disclosure policy of the output (checked field by field on the last line). "
            f"You may print: counts, shares and summary statistics ({names}) of groups of at "
            f"least min_cell = {self.min_cell} rows, as cells {{'n': rows, ...}} keyed by column "
            "names or words quoted in your command. "
            f"You may not print: {never}. "
            f"A field that breaks a rule comes back as {{'{WITHHELD_KEY}': reason_code}}; the "
            "other fields come back as printed."
        )

    def sift(
        self, payload: Any, *, allowed: frozenset[str] = frozenset()
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """The payload with each field that breaks a rule replaced, and the codes of the rules
        broken (one per field). Not an object: nothing passes (``rows``). Open: all of it."""
        if self.open:
            return (dict(payload) if isinstance(payload, Mapping) else {"value": payload}), []
        if not isinstance(payload, Mapping):
            return None, [RAW_ROWS]
        broken: list[str] = []
        words = allowed | EXEC_STATISTICS | EXTREMES | LABELS
        if is_cell(payload) and payload["n"] < self.min_cell:
            return None, [SMALL_CELL]
        return self._object(payload, words, broken), broken

    def _held(self, code: str, broken: list[str]) -> dict[str, str]:
        broken.append(code)
        return {WITHHELD_KEY: code}

    def _object(self, node: Mapping[Any, Any], words: frozenset[str], broken: list[str]) -> dict:
        out: dict[str, Any] = {}
        hidden = 0
        for key, value in node.items():
            if not isinstance(key, str) or key not in words:
                # the key may be a raw value; rows under it are named as rows
                hidden += 1
                code = RAW_ROWS if _rows(value) else RAW_STRING
                out[f"{WITHHELD_KEY}_{hidden}"] = self._held(code, broken)
                continue
            out[key] = self._value(key, value, words, broken)
        return out

    def _value(self, key: str, value: Any, words: frozenset[str], broken: list[str]) -> Any:
        if key in EXTREMES:
            return self._held(EXTREME, broken)
        if is_cell(value):
            if value["n"] < self.min_cell:
                return self._held(SMALL_CELL, broken)
            return self._object(value, words, broken)
        if isinstance(value, Mapping):
            return self._object(value, words, broken)
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int | float):
            return value if key in EXEC_STATISTICS else self._held(UNNAMED, broken)
        if isinstance(value, str):
            return value if value in words else self._held(RAW_STRING, broken)
        if isinstance(value, list | tuple):
            if value and all(isinstance(v, str) for v in value):
                return (
                    list(value)
                    if all(v in words for v in value)
                    else self._held(RAW_STRING, broken)
                )
            if value and all(is_cell(v) for v in value):
                return [self._value(key, v, words, broken) for v in value]
            if not value:
                return []
        return self._held(RAW_ROWS, broken)
