"""Findings from the researcher's independent answers: where the answer to a sealed question
differs from the agent's own pick, the plan lists the difference. A finding blocks nothing and
changes no verdict; the answer itself still decides the value or the label. Only structured
answers are compared (a number or an option), never free text."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace

from logos_experiment_design.workspace import mapping, put

KEY = "answer_findings"


def findings_of(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The findings of hypothesis ``hid``, in the order they were recorded."""
    return list(mapping(ws, KEY).get(hid) or [])


def replace(ws: Workspace, hid: str, kind: str, found: list[dict[str, Any]]) -> None:
    """Make ``found`` the findings of ``kind`` for ``hid``: an earlier one of that kind goes, so a
    value stated again is judged once."""
    with ws.exclusive():
        kept = [f for f in findings_of(ws, hid) if f["kind"] != kind]
        put(ws, KEY, {**mapping(ws, KEY), hid: [*kept, *found]}, Actor.code)
