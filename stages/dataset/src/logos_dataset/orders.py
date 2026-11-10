"""Text labels with an order, coded as numbers. A model named the kind ``ordered_labels`` for a
column of the question ("Less than 1 year", "1", ..., "More than 50 years"); an agent then proposes,
with the tool ``encode_order``, the order of the labels and a number for each. Code keeps the
coding only when every label of the file is coded once and no label is new, the numbers rise in the
order given, and each number agrees with the numbers its label holds: a label that says "less
than" is coded at most its number, one that says "more than" at least its number, any other label
within its numbers. Code marks the labels that say "less than" or "more than" as cut off below or
above. The coding is a proposal on the data card until the researcher confirms it; the values of
the column do not change."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import kinds
from logos_dataset.card import listed_levels
from logos_dataset.workspace import limits_of, put, question_columns

ENCODINGS = "order_encodings"
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_BELOW = re.compile(r"\b(?:less than|fewer than|under|below|younger than|up to)\b", re.IGNORECASE)
_ABOVE = re.compile(r"\b(?:more than|over|above|older than|or more)\b|\+", re.IGNORECASE)


@dataclass
class Call:
    """What ``encode_order`` is asked to check: the column and the labels lowest first, each with
    its number."""

    ws: Workspace
    column: str
    labels: list[dict[str, Any]]


def _levels(ws: Workspace, column: str) -> list[str]:
    found = next(
        (v for v in (ws.get("data_card") or {}).get("variables", []) if v["name"] == column), None
    )
    return [] if found is None else listed_levels(found)


def candidates(ws: Workspace) -> list[str]:
    """The columns of the question whose kind code found to be text labels with an order."""
    held = kinds.records(ws)
    return [
        c
        for c in question_columns(ws)
        if (held.get(c) or {}).get("kind") == "ordered_labels" and held[c].get("fit")
    ]


def encodings(ws: Workspace) -> dict[str, Any]:
    return dict(ws.get(ENCODINGS) or {})


def open_columns(ws: Workspace) -> list[str]:
    held = encodings(ws)
    return [c for c in candidates(ws) if c not in held]


def _pairs(call: Call) -> list[tuple[str, Any]]:
    return [(str(x.get("label", "")), x.get("value")) for x in call.labels]


def _known(call: Call) -> str | None:
    if call.column in candidates(call.ws):
        return None
    return f"{call.column} is not offered; the columns are: {', '.join(candidates(call.ws))}"


def _each_once(call: Call) -> str | None:
    if _known(call):
        return None
    held = _levels(call.ws, call.column)
    given = [label for label, _ in _pairs(call)]
    if new := sorted({x for x in given if x not in held}):
        return f"these labels are not in {call.column}: {', '.join(new)}"
    if twice := sorted({x for x in given if given.count(x) > 1}):
        return f"these labels are coded more than once: {', '.join(twice)}"
    left = [x for x in held if x not in given]
    return f"these labels are not coded: {', '.join(left)}" if left else None


def _numbers(call: Call) -> str | None:
    bad = [label for label, value in _pairs(call) if not isinstance(value, int | float)]
    return f"these labels have no number: {', '.join(bad)}" if bad else None


def _rising(call: Call) -> str | None:
    if _numbers(call):
        return None
    values = [float(v) for _, v in _pairs(call)]
    falls = [
        f"{a} then {b}"
        for (a, x), (b, y) in zip(_pairs(call), _pairs(call)[1:], strict=False)
        if float(y) <= float(x)
    ]
    return None if len(values) < 2 or not falls else f"the numbers do not rise: {'; '.join(falls)}"


def agrees(label: str, value: float) -> bool:
    """Whether ``value`` agrees with the numbers ``label`` holds."""
    found = [float(n) for n in _NUMBER.findall(label)]
    if not found:
        return True
    if _BELOW.search(label):
        return value <= min(found)
    if _ABOVE.search(label):
        return value >= max(found)
    return min(found) <= value <= max(found)


def bound(label: str) -> str | None:
    """``below`` for a label that says less than its number, ``above`` for more than: the value is
    cut off there."""
    if not _NUMBER.search(label):
        return None
    if _BELOW.search(label):
        return "below"
    return "above" if _ABOVE.search(label) else None


def _agree(call: Call) -> str | None:
    if _numbers(call):
        return None
    wrong = [label for label, value in _pairs(call) if not agrees(label, float(value))]
    if wrong:
        return f"these numbers do not agree with the numbers of their label: {', '.join(wrong)}"
    return None


#: The hard rules of ``encode_order``: the tool description prints them and the same list checks
#: the call.
RULES = (
    ToolRule(
        "Name a column by its id, one of those the argument offers.",
        _known,
        "choose the column from the ids the argument offers",
    ),
    ToolRule(
        "Every label of the column is coded exactly once, spelled as the column spells it, and no "
        "label is new.",
        _each_once,
        "list each label of the column once, as the column spells it",
    ),
    ToolRule("Every label has a number.", _numbers, "give each label its number"),
    ToolRule(
        "The labels go lowest first and their numbers rise.",
        _rising,
        "put the labels in order and give each a larger number than the one before",
    ),
    ToolRule(
        'A number agrees with the numbers of its label: a label that says "less than" N gets at '
        'most N, one that says "more than" N at least N, any other label a number within its own.',
        _agree,
        "take the number from the label itself",
    ),
)


def record(ws: Workspace, column: str, labels: list[dict[str, Any]]) -> None:
    """Keep the coding as a proposal, with the cut-off code read from each label."""
    kept = [
        {"label": str(x["label"]), "value": float(x["value"]), "bound": bound(str(x["label"]))}
        for x in labels
    ]
    put(ws, ENCODINGS, {**encodings(ws), column: {"labels": kept, "status": "proposed"}})


def confirm(ws: Workspace, column: str) -> None:
    """The researcher confirmed the coding of ``column``."""
    held = encodings(ws)
    put(ws, ENCODINGS, {**held, column: {**held[column], "status": "confirmed"}})


def value_range(entry: dict[str, Any]) -> tuple[float, float]:
    values = [x["value"] for x in entry["labels"]]
    return min(values), max(values)


def lines(ws: Workspace) -> list[str]:
    """The codings as lines of the data card."""
    out = []
    for column, entry in encodings(ws).items():
        low, high = value_range(entry)
        shown = "; ".join(
            f"{x['label']} = {x['value']:g}" + (f" (cut off {x['bound']})" if x["bound"] else "")
            for x in entry["labels"]
        )
        state = (
            "confirmed by the researcher"
            if entry["status"] == "confirmed"
            else "a proposal until the researcher confirms it"
        )
        out.append(f"- {column}: {shown}. Range {low:g} to {high:g}; {state}.")
    return out


def check_order_encodings(ws: Workspace) -> CheckResult:
    """Met when every column of the question with ordered text labels has a coding; not applicable
    when none has."""
    if not limits_of(ws).encode_orders or not candidates(ws):
        return CheckResult(True, not_applicable=True)
    left = open_columns(ws)
    if not left:
        return CheckResult(True)
    return CheckResult(
        False,
        "these columns hold text labels with an order; code them with encode_order: "
        + ", ".join(left),
    )
