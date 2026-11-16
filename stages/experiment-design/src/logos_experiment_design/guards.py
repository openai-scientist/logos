"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import Actor, Workspace, current_workspace

from logos_experiment_design import items
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.estimands import DEFINE_ESTIMAND
from logos_experiment_design.tools.family import CHANGE_FAMILY, SET_ADJUSTMENT, SET_COMPARISON
from logos_experiment_design.tools.lock import LOCK_PLAN, lock_refusal
from logos_experiment_design.workbench import state as workbench

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({DEFINE_ESTIMAND, LOCK_PLAN, *ACTIONS})
LOCKED = "the plan is locked; a change now is a deviation for the execution stage"
#: The changes the agent makes to a design code built: each rebuilds the design in code.
WORKBENCH_CHANGES = frozenset(
    {CHANGE_FAMILY.name, SET_ADJUSTMENT.name, SET_COMPARISON.name, LOCK_PLAN}
)


def locked_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """After the lock no action changes the plan. A lock that no longer matches the plan it was
    made for hands nothing to the next stage, so lock_plan may ask the researcher again."""
    ws = current_workspace()
    if action.name not in PLAN_CHANGING or ws.get("lock") is None:
        return None
    if action.name == LOCK_PLAN and not items.check_lock(ws).ok:
        return None
    return LOCKED


def lock_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """The lock waits until every other item is met, so the researcher is never asked early."""
    if action.name != LOCK_PLAN:
        return None
    return lock_refusal(current_workspace())


def _reminded(ws: Workspace) -> list[str]:
    return list(ws.get(workbench.LOCK_REMINDED) or [])


def _unasked(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock and the agent was not yet reminded of, by name:
    a question nobody put to the researcher, a design that gave no answer on real rows. The agent
    decides: the reminder comes once for each, and the next lock_plan passes."""
    found = {}
    if any(g["kind"] == workbench.TIMING_NOT_ASKED for g in workbench.gaps_of(ws)):
        found["timing"] = (
            "nobody asked which columns came before the exposure, so the design adjusts for none "
            "of the columns whose timing is open (confirm_timing asks)"
        )
    known = ws.get(workbench.MARGIN_NOT_KNOWN) or []
    for gap in workbench.gaps_of(ws):
        if gap["kind"] == "sesoi_not_set" and gap["field"] not in known:
            found[f"margin {gap['field']}"] = (
                f"nobody asked the smallest effect that matters for {gap['field']}, so its result "
                "will say a direction only and no power is measured (ask_margin asks)"
            )
        if gap["kind"] == workbench.FIRST_ANSWER_NOT_COMPUTED:
            found[f"first answer {gap['field']}"] = (
                f"the design of {gap['field']} gave no answer on the exploration rows, so its "
                "confirmation run is likely to fail too and the test would be spent with no "
                "result (the gap says what makes it compute; set_adjustment or change_family "
                "changes the design)"
            )
    return {name: text for name, text in found.items() if name not in _reminded(ws)}


def workbench_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """In a workbench run code builds the design: the agent changes a family and asks for the lock,
    and reads the rest. A reading of the design that holds a digit is refused, because a number
    comes from code."""
    ws = current_workspace()
    if not workbench.on(ws):
        return None
    if action.name == LOCK_PLAN and any(c.isdigit() for c in str(args.get("explanation") or "")):
        return (
            "the explanation holds a digit: say it in words and leave every number to the objects "
            "of the plan, then call lock_plan again"
        )
    if action.name == LOCK_PLAN and (unasked := _unasked(ws)):
        ws.put(workbench.LOCK_REMINDED, sorted({*_reminded(ws), *unasked}), Actor.code)
        return (
            "these can still be put right, and a locked plan cannot be: "
            + "; ".join(unasked[name] for name in sorted(unasked))
            + ". Act on them now, or call lock_plan again to lock as it is: the plan then keeps "
            "each as a gap"
        )
    if (
        action.name in PLAN_CHANGING
        and action.name not in WORKBENCH_CHANGES
        and action.group.value != "read_compute"
    ):
        return (
            "code built the design of this run: change a family with change_family, the "
            "adjustment with set_adjustment, the order of a comparison with set_comparison, read "
            "the rest, and call lock_plan when the researcher is ready"
        )
    return None


GUARDS = [locked_guard, workbench_guard, lock_guard]
