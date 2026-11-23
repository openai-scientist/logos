"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import Actor, Workspace, current_workspace

from logos_experiment_design import items
from logos_experiment_design.tools import (
    ACTIONS,
    ASK_COMPARISON,
    ASK_MARGIN,
    ASK_RESEARCHER,
    CONFIRM_TIMING,
    RECORD_PRIOR_KNOWLEDGE,
    RECORD_STUDENT_FORECASTS,
)
from logos_experiment_design.tools.dag import SET_DAG
from logos_experiment_design.tools.lock import LOCK_PLAN, REOPEN_LOCK, lock_refusal
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.task import still_open
from logos_experiment_design.workspace import exploring

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({LOCK_PLAN, *ACTIONS}) - {REOPEN_LOCK}
LOCKED = (
    "the plan is locked, and only the researcher can reopen it: if the plan must change, call "
    "reopen_lock with the change and why, which asks them; once they reopen it, change the plan "
    "and call lock_plan, which asks them to lock it again. Left locked, a change is a deviation "
    "for the execution stage"
)
#: Code writes the causal diagram whole from the hypothesis and the choices on record, and writes
#: it again on every rebuild (after a timing answer, a margin, a family): a diagram typed whole by
#: the agent would be lost at the next one. The tool stays for code, which draws it through the
#: same checks.
REFUSED = {
    SET_DAG.name: "code writes the causal diagram from the hypothesis and the choices on record, "
    "and writes it again whenever the design is rebuilt, so a diagram typed whole would be lost. "
    "State the part you choose and your reason: change_family, set_adjustment, set_comparison, "
    "set_population, set_negative_control or set_fork; code fills the rest",
}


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


#: The questions to the researcher the first round leaves out: it asks one, the direction.
FIRST_ROUND_QUESTIONS = frozenset(
    a.name
    for a in (
        CONFIRM_TIMING,
        ASK_MARGIN,
        ASK_COMPARISON,
        RECORD_STUDENT_FORECASTS,
        RECORD_PRIOR_KNOWLEDGE,
        ASK_RESEARCHER,
    )
)
FIRST_ROUND = (
    "this is the first experiment brief and it asks the researcher one question, the direction "
    "at lock_plan: leave this part as it is, the plan states it as a gap, and the confirmation "
    "round asks it before any test is locked"
)


def first_round_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """The first round puts no question of its own to the researcher: timing, the smallest
    effect, the comparison, the forecast, the prior look and the agent's own questions are gaps
    the plan states, and the round that locks a test asks them."""
    if action.name in FIRST_ROUND_QUESTIONS and exploring(current_workspace()):
        return FIRST_ROUND
    return None


def _reminded(ws: Workspace) -> list[str]:
    return list(ws.get(workbench.LOCK_REMINDED) or [])


def _unasked(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock (``task.still_open``) and the agent was not
    yet reminded of, by name. The reminder comes once for each, and the next lock_plan passes."""
    return {name: text for name, text in still_open(ws).items() if name not in _reminded(ws)}


def design_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """Code builds the first design and the agent may change any part of it it has a reason to
    change, through the tool of that part; a refusal here names the boundary it keeps
    (``REFUSED``). A reading of the design that holds a digit is refused, because a number comes
    from code."""
    ws = current_workspace()
    if action.name == LOCK_PLAN and any(c.isdigit() for c in str(args.get("explanation") or "")):
        return (
            "the explanation holds a digit: say it in words and leave every number to the objects "
            "of the plan, then call lock_plan again"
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
    return REFUSED.get(action.name)


GUARDS = [locked_guard, first_round_guard, design_guard, lock_guard]
