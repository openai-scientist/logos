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

from logos_dataset import impact
from logos_dataset.workspace import findings_of, limits_of, put, put_findings, question_columns

READINGS = "gap_readings"  # the sentences by "column|by"
CHECK_ID = "gated_missing"
MAX_EXPLANATION = 240
#: Below this share of the empty cells the gate does not account for them, so it explains nothing.
MIN_GATED_SHARE = 0.9
READING = "A model reads the pattern as: "
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Call:
    """What ``explain_finding`` is asked to check."""

    ws: Workspace
    finding: str  # the id of the gap
    text: str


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
)


def with_reading(ws: Workspace, finding: Finding) -> Finding:
    """The finding with the reading of its gap, when one was kept."""
    if finding.check_id != CHECK_ID or len(finding.columns) != 2:
        return finding
    said = readings(ws).get(key(*finding.columns))
    if not said:
        return finding
    return finding.model_copy(
        update={
            "explanation": said,
            "text": f"{finding.text} {READING}{said} (a reading, not confirmed)",
        }
    )


def record(ws: Workspace, finding: str, text: str) -> None:
    """Keep the reading and put it on the finding of the gap."""
    gate = next(g for g in gates(ws) if g["id"] == finding)
    put(ws, READINGS, {**readings(ws), key(*gate["columns"]): text.strip()})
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
