"""set_aside: leave a hypothesis out of the plan when its program does not compute on the twin.

One hypothesis that cannot be tested must not hold the lock of the others. The plan records the
hypothesis, why it was set aside and, when it was the primary, which hypothesis took its place."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import programs
from logos_experiment_design.problem_words import say
from logos_experiment_design.tools.common import refuse, unknown_hypothesis
from logos_experiment_design.workspace import (
    aside_of,
    hypotheses_of,
    hypothesis_of,
    mapping,
    put,
)

SET_ASIDE = ActionType(name="experiment_design.set_aside", group=ActionGroup.object_drafting)
#: The different programs of a hypothesis that must fail on the twin before it may be set aside:
#: the first one and its repair.
FAILED_PROGRAMS = 2


class AsideArgs(BaseModel):
    hypothesis_id: str
    reason: str = Field(
        min_length=1,
        description="Why the hypothesis cannot be tested: what failed on the twin and what the "
        "repair tried.",
    )


def aside_problem(ws: Workspace, hid: str) -> str | None:
    """Why ``hid`` may not be set aside now, or None."""
    if reason := unknown_hypothesis(ws, hid):
        return reason
    held = hypothesis_of(ws, hid) or {}
    if held.get("origin") == "student" or held.get("approved_by") == "researcher":
        return (
            f"{hid} is a claim the researcher chose to test, so the plan keeps it and states "
            "its gaps"
        )
    if ws.get("lock") is not None:
        return "the plan is locked already"
    current = programs.current(ws, hid)
    status = mapping(ws, "compile_status").get(hid)
    if current is None or not status or status["program_sha256"] != programs.sha(current):
        return (
            f"{hid}: run run_diagnosis on its current program first; set it aside only if it fails"
        )
    if status["main"] == "ok":
        return f"{hid}: its program computes on the twin, so nothing is set aside"
    if len(status.get("failed_shas") or []) < FAILED_PROGRAMS:
        return (
            f"{hid}: only one program of it has failed ({status['main']}). Change the program "
            "once (change_family, set_comparison, set_adjustment or set_population) and run "
            "run_diagnosis again; set the hypothesis aside only if "
            "the repaired program still does not compute"
        )
    if len(hypotheses_of(ws)) < 2:
        return f"{hid}: it is the last hypothesis of the plan, so it cannot be set aside"
    return None


def record_aside(ws: Workspace, hid: str, reason: str) -> None:
    """Leave ``hid`` out of the plan; when it was the primary, the first one left takes its role."""
    from logos_experiment_design.workbench.build import refresh_power  # noqa: PLC0415

    was_primary = bool((hypothesis_of(ws, hid) or {}).get("primary"))
    remaining = [h["id"] for h in hypotheses_of(ws) if h["id"] != hid]
    status = mapping(ws, "compile_status").get(hid) or {}
    record: dict[str, Any] = {
        "reason": reason,
        "failure": status.get("main", "not_diagnosed"),
        "was_primary": was_primary,
        "new_primary": remaining[0] if was_primary else None,
    }
    put(ws, "set_aside", {**aside_of(ws), hid: record})
    stored = mapping(ws, "programs").get(record["new_primary"] or "")
    if stored is not None:
        # the program of the new primary carries the role the plan states
        put(
            ws,
            "programs",
            {**mapping(ws, "programs"), record["new_primary"]: {**stored, "role": "primary"}},
        )
    for kept in remaining:
        refresh_power(ws, kept)


def _set(ctx: RunContext, args: AsideArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if problem := aside_problem(ws, hid):
        return refuse(problem)
    record_aside(ws, hid, args.reason.strip())
    return {"ok": True, "set_aside": hid, "new_primary": aside_of(ws)[hid]["new_primary"]}


def _aside_texts(ws: Workspace, key: str) -> list[str]:
    """Each hypothesis set aside in a sentence of template ``key`` (or ``key`` and ``_primary``):
    what it claimed, why it was set aside and, for a primary, the hypothesis that took its place."""
    lines = []
    for hid, record in aside_of(ws).items():
        statement = next((h["statement"] for h in ws.get("hypotheses") or [] if h["id"] == hid), "")
        parts = {"hid": hid, "statement": statement, "reason": record["reason"]}
        if record.get("was_primary"):
            lines.append(say(f"{key}_primary", new=record["new_primary"], **parts))
        else:
            lines.append(say(key, **parts))
    return lines


def set_aside_words(ws: Workspace) -> list[str]:
    """Each hypothesis set aside in a sentence."""
    return _aside_texts(ws, "aside_line")


def aside_gaps(ws: Workspace) -> list[str]:
    """One gap for each hypothesis set aside, so the hand-off says it is not in the plan."""
    return _aside_texts(ws, "aside_gap")


def aside_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_aside",
                "Leave a hypothesis out of the plan because its program does not compute on the "
                "twin. Allowed only when two different programs of it failed there (the first and "
                "its repair) and another hypothesis remains. The plan locks with the rest, records "
                "the hypothesis as set aside, and when it was the primary the first hypothesis "
                "left becomes the primary.",
                AsideArgs,
                _set,
                mutates=True,
            ),
            SET_ASIDE.name,
        )
    ]
