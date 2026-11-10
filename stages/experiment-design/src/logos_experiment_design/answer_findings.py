"""Findings from the researcher's independent answers: where the answer to a sealed question
differs from the agent's own pick, the plan lists the difference. A finding blocks nothing and
changes no verdict; the answer itself still decides the value or the label. Only structured
answers are compared (a number or an option), never free text."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace

from logos_experiment_design.workspace import limits_of, mapping, put

KEY = "answer_findings"
FIRST_MARGIN_KEY = "sesoi_first_proposals"


def findings_of(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The findings of hypothesis ``hid``, in the order they were recorded."""
    return list(mapping(ws, KEY).get(hid) or [])


def replace(ws: Workspace, hid: str, kind: str, found: list[dict[str, Any]]) -> None:
    """Make ``found`` the findings of ``kind`` for ``hid``: an earlier one of that kind goes, so a
    value stated again is judged once."""
    kept = [f for f in findings_of(ws, hid) if f["kind"] != kind]
    put(ws, KEY, {**mapping(ws, KEY), hid: [*kept, *found]}, Actor.code)


def note_first_margin(ws: Workspace, hid: str, sesoi: float) -> None:
    """Keep the first margin shown to the researcher for ``hid``: the agent's own proposal."""
    first = mapping(ws, FIRST_MARGIN_KEY)
    if hid not in first:
        put(ws, FIRST_MARGIN_KEY, {**first, hid: sesoi}, Actor.code)


def within(ws: Workspace, proposed: float, stated: float) -> bool:
    """Whether ``stated`` is within ``margin_tolerance`` of ``proposed``, as a share of it."""
    if stated == proposed:
        return True
    if not proposed:
        return False
    return abs(stated - proposed) / abs(proposed) <= limits_of(ws).margin_tolerance


def judge_margin(ws: Workspace, hid: str, stated: float) -> None:
    """Compare the margin the researcher accepted with the agent's first proposal. A relative
    difference above ``margin_tolerance`` is one finding; a close value leaves none."""
    proposed = mapping(ws, FIRST_MARGIN_KEY).get(hid)
    if proposed is None:
        return
    tolerance = limits_of(ws).margin_tolerance
    found = []
    if not within(ws, proposed, stated):
        found.append(
            {
                "kind": "margin",
                "agent": proposed,
                "researcher": stated,
                "text": (
                    f"The agent proposed a margin of {proposed} and the researcher stated "
                    f"{stated}, which differs by more than {tolerance:.0%}; the researcher's "
                    "value is the one used."
                ),
            }
        )
    replace(ws, hid, "margin", found)
