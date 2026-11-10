"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import current_workspace

from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.estimands import DEFINE_ESTIMAND
from logos_experiment_design.tools.lock import LOCK_PLAN, lock_refusal

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({DEFINE_ESTIMAND, LOCK_PLAN, *ACTIONS})
LOCKED = "the plan is locked; a change now is a deviation for the execution stage"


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


GUARDS = [locked_guard, lock_guard]
