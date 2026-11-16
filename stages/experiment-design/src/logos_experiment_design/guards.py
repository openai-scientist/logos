"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import current_workspace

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
    """After the lock no action changes the plan."""
    if action.name in PLAN_CHANGING and current_workspace().get("lock") is not None:
        return LOCKED
    return None


def lock_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """The lock waits until every other item is met, so the researcher is never asked early."""
    if action.name != LOCK_PLAN:
        return None
    return lock_refusal(current_workspace())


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
