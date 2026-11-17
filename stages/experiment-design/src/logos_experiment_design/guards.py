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
from logos_experiment_design.tools.lock import LOCK_PLAN, lock_refusal
from logos_experiment_design.tools.program import SET_PROGRAM
from logos_experiment_design.tools.protocol import SET_PROTOCOL
from logos_experiment_design.tools.robustness import SET_ROBUSTNESS
from logos_experiment_design.tools.tiers import CHOOSE_MODEL_FORM
from logos_experiment_design.workbench import choices
from logos_experiment_design.workbench import state as workbench

#: Every action that changes the plan or what the plan is judged on.
PLAN_CHANGING = frozenset({DEFINE_ESTIMAND, LOCK_PLAN, *ACTIONS})
LOCKED = "the plan is locked; a change now is a deviation for the execution stage"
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
    a question nobody put to the researcher, a design that gave no answer on real rows, a
    population the question names and no design reads. It informs and orders nothing: the agent
    decides, the reminder comes once for each, and the next lock_plan passes."""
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
        if gap["kind"] == "population_not_filtered" and (
            unmet := choices.not_filtered(ws, gap["field"])
        ):
            found[f"population {gap['field']}"] = (
                f"for {gap['field']} "
                + "; ".join(choices.every_row_words(r) for r in unmet)
                + " (set_population chooses the rows; the plan says it when nobody does)"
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
        return (
            "these can still be put right, and a locked plan cannot be: "
            + "; ".join(unasked[name] for name in sorted(unasked))
            + ". Act on them now, or call lock_plan again to lock as it is: the plan then keeps "
            "each as a gap"
        )
    return WORKBENCH_REFUSED.get(action.name)


GUARDS = [locked_guard, workbench_guard, lock_guard]
