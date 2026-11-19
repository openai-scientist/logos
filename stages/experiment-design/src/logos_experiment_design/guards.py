"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import Actor, Workspace, current_workspace

from logos_experiment_design import items
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools.dag import SET_DAG
from logos_experiment_design.tools.decision import SET_DECISION_RULE
from logos_experiment_design.tools.estimands import DEFINE_ESTIMAND
from logos_experiment_design.tools.lock import LOCK_PLAN, REOPEN_LOCK, lock_refusal
from logos_experiment_design.tools.program import SET_PROGRAM
from logos_experiment_design.tools.protocol import SET_PROTOCOL
from logos_experiment_design.tools.robustness import SET_ROBUSTNESS
from logos_experiment_design.tools.tiers import CHOOSE_MODEL_FORM
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.task import still_open, unmeasured_words

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({DEFINE_ESTIMAND, LOCK_PLAN, *ACTIONS}) - {REOPEN_LOCK}
LOCKED = (
    "the plan is locked, and only the researcher can reopen it: if the plan must change, call "
    "reopen_lock with the change and why, which asks them; once they reopen it, change the plan "
    "and call lock_plan, which asks them to lock it again. Left locked, a change is a deviation "
    "for the execution stage"
)
#: Code writes these objects whole from the hypothesis and the choices on record, and writes them
#: again on every rebuild (after a timing answer, a margin, a family): an object typed whole by
#: the agent would be lost at the next one, and a whole program could carry a number no code made.
_REBUILT = (
    "in a workbench run code writes the {what} from the hypothesis and the choices on record, "
    "and writes it again whenever the design is rebuilt, so a {what} typed whole would be lost. "
    "State the part you choose and your reason: change_family, set_adjustment, set_comparison, "
    "set_population, set_negative_control or set_fork; code fills the rest"
)
#: The plan-changing actions a workbench run refuses, each with the boundary it keeps. Every other
#: action is open, with the checks its own tool makes.
WORKBENCH_REFUSED = {
    SET_PROGRAM.name: _REBUILT.format(what="program"),
    DEFINE_ESTIMAND: _REBUILT.format(what="estimand"),
    SET_PROTOCOL.name: _REBUILT.format(what="protocol"),
    SET_DAG.name: _REBUILT.format(what="causal diagram"),
    SET_ROBUSTNESS.name: _REBUILT.format(what="robustness plan")
    + "; code writes the missing-data handling (complete cases) and its note",
    CHOOSE_MODEL_FORM.name: "in a workbench run change_family sets the family, from the same "
    "menu, and code rebuilds the design on it; a family recorded apart from the program would "
    "not change what is computed",
    SET_DECISION_RULE.name: "the smallest effect that matters is the researcher's (S4): "
    "ask_margin asks them, and code writes the rule from their answer and the hypothesis",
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
    """The lock waits until every other item is met, so the researcher is never asked early."""
    if action.name != LOCK_PLAN:
        return None
    return lock_refusal(current_workspace())


def _reminded(ws: Workspace) -> list[str]:
    return list(ws.get(workbench.LOCK_REMINDED) or [])


def _unasked(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock (``task.still_open``) and the agent was not
    yet reminded of, by name. The reminder comes once for each, and the next lock_plan passes."""
    return {name: text for name, text in still_open(ws).items() if name not in _reminded(ws)}


def workbench_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """In a workbench run code builds the first design and the agent may change any part of it it
    has a reason to change, through the tool of that part; a refusal here names the boundary it
    keeps (``WORKBENCH_REFUSED``). A reading of the design that holds a digit is refused, because
    a number comes from code."""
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
        # everything open at once, so the order of the work is the agent's, not the refusals'
        waits = unmeasured_words(ws)
        return (
            "these can still be put right, and a locked plan cannot be: "
            + "; ".join(unasked[name] for name in sorted(unasked))
            + ". Act on them now, or call lock_plan again to lock as it is: the plan then keeps "
            "each as a gap"
            + (f". Before lock_plan can ask the researcher, also: {waits}" if waits else "")
        )
    return WORKBENCH_REFUSED.get(action.name)


GUARDS = [locked_guard, workbench_guard, lock_guard]
