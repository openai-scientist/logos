"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import Actor, Workspace, current_workspace

from logos_experiment_design import items
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.lock import LOCK_PLAN, REOPEN_LOCK, lock_refusal
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.task import still_open
from logos_experiment_design.workspace import number_free

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({LOCK_PLAN, *ACTIONS}) - {REOPEN_LOCK}
LOCKED = (
    "the plan is locked, and only the researcher can reopen it: if the plan must change, call "
    "reopen_lock with the change and why, which asks them; once they reopen it, change the plan "
    "and call lock_plan, which asks them to lock it again. Left locked, a change is a deviation "
    "for the execution stage"
)


def locked_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """After the lock no action changes the plan until the researcher reopens it (reopen_lock).
    A lock that no longer matches the plan it was made for hands nothing to the next stage, so
    lock_plan may ask the researcher again."""
    ws = current_workspace()
    if action.name == REOPEN_LOCK:
        return None if ws.get("lock") is not None else "the plan is not locked: nothing to reopen"
    if action.name not in PLAN_CHANGING or ws.get("lock") is None:
        return None
    if action.name == LOCK_PLAN and not items.check_lock(ws).ok:
        return None
    return LOCKED


def lock_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """The lock waits for what it stands on: an estimand of each hypothesis and a program with a
    golden output on the twin. The researcher's approval is the lock itself."""
    if action.name != LOCK_PLAN:
        return None
    return lock_refusal(current_workspace())


def _reminded(ws: Workspace) -> list[str]:
    return list(ws.get(workbench.LOCK_REMINDED) or [])


def _unasked(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock (``task.still_open``) and the agent was not
    yet reminded of, by name. The reminder comes once for each, and the next lock_plan passes."""
    reminded = _reminded(ws)
    return {
        name: text
        for name, text in still_open(ws).items()
        if name not in reminded and name != "timing" and not name.startswith("margin ")
    }


def design_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """Code builds the first design and the agent may change any part of it it has a reason to
    change, through the tool of that part. A reading of the design that holds a number is refused,
    because a number comes from code; the number in a column name or a hypothesis id and a number
    the researcher typed are not a result."""
    ws = current_workspace()
    if action.name == LOCK_PLAN:
        checked = number_free(ws, str(args.get("explanation") or ""))
        if not checked.ok:
            # the digit itself is named, so one rewrite is enough
            return (
                f"the explanation holds a digit ({checked.reason}): say it in words and leave "
                "every number to the objects of the plan, then call lock_plan again"
            )
    if action.name == LOCK_PLAN and (unasked := _unasked(ws)):
        ws.put(workbench.LOCK_REMINDED, sorted({*_reminded(ws), *unasked}), Actor.code)
        # everything open at once, so the order of the work is the agent's, not the refusals'
        return (
            "these can still be put right, and a locked plan cannot be: "
            + "; ".join(unasked[name] for name in sorted(unasked))
            + ". Act on them now, or call lock_plan again to lock as it is: the plan then keeps "
            "each as a gap"
        )
    return None


GUARDS = [locked_guard, design_guard, lock_guard]
