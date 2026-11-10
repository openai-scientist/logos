"""The gaps of the questionnaire, read in plain words. Code finds the columns that have no value at
some levels of another column (a ``gated_missing`` finding). An agent reads the labels and the
meanings of the two columns and says, in one sentence, the likely reason ("the question was asked
only of people who have a job") with the tool ``explain_finding``. Code keeps the sentence only
when it matches the pattern code found: it names both columns, holds every level of the gate
and no number the levels lack. The reading is kept beside the finding as a reading, never as a
fact, and it survives a new screening."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff_dataset import Finding
from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import derived, impact
from logos_dataset.workspace import (
    dictionary_of,
    findings_of,
    limits_of,
    outcome_column,
    put,
    put_findings,
    question_columns,
)

READINGS = "gap_readings"  # the sentences by "column|by"
TESTS = "gap_tests"  # what the table said of a tested sentence, by "column|by"
CHECK_ID = "gated_missing"
MAX_EXPLANATION = 240
#: Below this share of the empty cells the gate does not account for them, so it explains nothing.
MIN_GATED_SHARE = 0.9
READING = "A model reads the pattern as: "
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Call:
    """What ``explain_finding`` is asked to check."""

    ws: Workspace
    finding: str  # the id of the gap
    text: str
    test: dict[str, Any] | None = None  # {"column": ..., "levels": [...]} the agent wants tried
    ctx: Any = None
    result: dict[str, Any] | None = None  # what the test counted


def key(column: str, by: str) -> str:
    return f"{column}|{by}"


def gates(ws: Workspace) -> list[dict[str, Any]]:
    """The gated_missing findings that matter: the gate accounts for the empty cells, the gap
    touches a column of the question, and it is among the ``top_findings`` of that kind with the
    highest impact. The other gaps need no reading."""
    named = question_columns(ws)
    found = [
        f
        for f in findings_of(ws)
        if f["check_id"] == CHECK_ID
        and len(f.get("columns", [])) == 2
        and f.get("levels")
        and ((f.get("statistic") or {}).get("value") or 0) >= MIN_GATED_SHARE
        and set(f["columns"]) & set(named)
    ]
    found.sort(key=lambda f: -impact.score(Finding.model_validate(f), named)["score"])
    return found[: limits_of(ws).top_findings]


def readings(ws: Workspace) -> dict[str, str]:
    return dict(ws.get(READINGS) or {})


def open_gates(ws: Workspace) -> list[dict[str, Any]]:
    """The gates nobody has read yet."""
    held = readings(ws)
    return [g for g in gates(ws) if key(*g["columns"]) not in held]


def _said(gate: dict[str, Any]) -> str:
    column, by = gate["columns"]
    return f"{gate['id']} ({column} is empty at the levels {', '.join(gate['levels'])} of {by})"


def open_ids(ws: Workspace) -> list[str]:
    """The ids of the gaps nobody has read yet: the values the tool offers."""
    return [g["id"] for g in open_gates(ws)]


def _gate(call: Call) -> dict[str, Any] | None:
    return next((g for g in gates(call.ws) if g["id"] == call.finding), None)


def _known_gate(call: Call) -> str | None:
    if _gate(call) is not None:
        return None
    named = "; ".join(_said(g) for g in gates(call.ws)) or "none"
    return f"{call.finding} is not such a gap; the gaps are: {named}"


def _columns(call: Call) -> list[str]:
    return (_gate(call) or {}).get("columns", [])


def _sentence(call: Call) -> str | None:
    text = call.text.strip()
    if text and len(text) <= MAX_EXPLANATION and text.endswith(".") and "…" not in text:
        return None if "..." not in text else "the sentence holds an ellipsis"
    return f"the sentence is empty, over {MAX_EXPLANATION} characters or does not end with a period"


def _names(call: Call) -> str | None:
    missing = [n for n in _columns(call) if n not in call.text]
    return f"the sentence does not name {', '.join(missing)}" if missing else None


def _levels(call: Call) -> str | None:
    gate = _gate(call)
    left = [x for x in (gate or {}).get("levels", []) if x not in call.text]
    return f"the sentence leaves out the levels {', '.join(left)}" if left else None


def _numbers(call: Call) -> str | None:
    gate = _gate(call)
    allowed = set(_NUMBER.findall(" ".join((gate or {}).get("levels", []))))
    extra = sorted(set(_NUMBER.findall(call.text)) - allowed)
    return f"the sentence holds the numbers {', '.join(extra)}" if extra else None


def _test_column(call: Call) -> str | None:
    if call.test is None:
        return None
    column = call.test.get("column")
    known = {r["column"] for r in dictionary_of(call.ws)}
    if column not in known:
        return f"the test names {column}, which is not a column of the table"
    if column in _columns(call):
        return "the test names a column of the gap itself; name the column that explains it"
    if column == outcome_column(call.ws):
        return "the test reads the outcome; the outcome is not read before the confirmatory run"
    return None


def _test_levels(call: Call) -> str | None:
    levels = (call.test or {}).get("levels")
    if call.test is None or (
        isinstance(levels, list) and levels and all(isinstance(x, str) and x for x in levels)
    ):
        return None
    return "the test lists the levels of its column as text, at least one"


def _test_holds(call: Call) -> str | None:
    """Runs the test: the first column of the gap is empty in every row holding the levels."""
    if call.test is None or _gate(call) is None or _test_column(call) or _test_levels(call):
        return None
    target = _columns(call)[0]

    answer = derived.complete_counts(
        call.ctx,
        call.ws,
        derived.recipe_of(call.ws),
        [[target]],
        within={call.test["column"]: {"levels": call.test["levels"]}},
        min_cell=limits_of(call.ws).min_cell,
    )
    if "error" in answer:
        return f"the table cannot be tested: {answer['error']}"
    held = answer["within"].get(call.test["column"], {})
    rows, filled = held.get("rows"), held.get("complete")
    call.result = {"rows": rows, "filled": filled}
    if rows is None or filled is None:
        return "the test reaches too few rows to say anything; name a column with more rows"
    if filled:
        return (
            f"not supported: {filled} of the {rows} rows that hold those levels of "
            f"{call.test['column']} have a value of {target}"
        )
    return None


#: The hard rules of ``explain_finding``: the tool description prints them and the same list
#: checks the call.
RULES = (
    ToolRule(
        "Name a finding by its id: a gap of the questionnaire whose levels of the second column "
        f"hold at least {int(MIN_GATED_SHARE * 100)}% of the first column's empty cells.",
        _known_gate,
        "choose the finding from the ids the argument offers",
    ),
    ToolRule(
        f"Write one sentence of at most {MAX_EXPLANATION} characters that ends with a period and "
        "has no ellipsis.",
        _sentence,
        "write one short sentence",
    ),
    ToolRule(
        "Name the column and the column it depends on exactly as written.",
        _names,
        "write both column names in the sentence",
    ),
    ToolRule(
        "Write every level of the gap exactly as the finding lists it.",
        _levels,
        "write each level of the second column in the sentence",
    ),
    ToolRule(
        "Use no number that is not inside a level.",
        _numbers,
        "say it without that number, a count or a share",
    ),
    ToolRule(
        "A test names another column of the table, not the outcome and not a column of the gap.",
        _test_column,
        "name the column that explains the gap",
    ),
    ToolRule(
        "A test lists at least one level of its column, as text.",
        _test_levels,
        "list the levels as text",
    ),
    ToolRule(
        "A test claims that the first column is empty in every row that holds those levels; code "
        "runs it and keeps the sentence only when it holds.",
        _test_holds,
        "name levels that hold only rows with no value, or leave the test out",
    ),
)


def with_reading(ws: Workspace, finding: Finding) -> Finding:
    """The finding with the reading of its gap, when one was kept. A reading the table tested says
    so, with the counts code made; it is never called confirmed."""
    if finding.check_id != CHECK_ID or len(finding.columns) != 2:
        return finding
    name = key(*finding.columns)
    said = readings(ws).get(name)
    if not said:
        return finding
    tested = (ws.get(TESTS) or {}).get(name)
    label = "a reading, not confirmed"
    if tested:
        label = (
            f"model, tested: {tested['rows']} rows hold {', '.join(tested['levels'])} of "
            f"{tested['column']} and none has a value of {finding.columns[0]}; not confirmed"
        )
    return finding.model_copy(
        update={"explanation": said, "text": f"{finding.text} {READING}{said} ({label})"}
    )


def record(ws: Workspace, finding: str, text: str, tested: dict[str, Any] | None = None) -> None:
    """Keep the reading, and what the table said of it, and put it on the finding of the gap."""
    gate = next(g for g in gates(ws) if g["id"] == finding)
    name = key(*gate["columns"])
    put(ws, READINGS, {**readings(ws), name: text.strip()})
    if tested:
        put(ws, TESTS, {**(ws.get(TESTS) or {}), name: tested})
    put_findings(ws, [with_reading(ws, Finding.model_validate(gate))])


def check_gap_readings(ws: Workspace) -> CheckResult:
    """Met when every gap that accounts for the empty cells has a reading; not applicable when the
    table has none."""
    found = gates(ws)
    if not found:
        return CheckResult(True, not_applicable=True)
    left = open_gates(ws)
    if not left:
        return CheckResult(True)
    return CheckResult(
        False,
        "these gaps of the questionnaire have no plain reading; say each with explain_finding: "
        + "; ".join(_said(g) for g in left),
    )
