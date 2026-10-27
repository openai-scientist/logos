"""set_decision_rule: the smallest effect of interest, direction and label of a hypothesis."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design.families import BOUNDS, metric_of, metric_words
from logos_experiment_design.plan import current_diagnosis
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import (
    DIRECTIONS,
    LABELS,
    hypothesis_of,
    limits_of,
    mapping,
    put,
)

SET_DECISION_RULE = ActionType(
    name="experiment_design.set_decision_rule", group=ActionGroup.content_judgment
)


class RuleArgs(BaseModel):
    hypothesis_id: str
    sesoi: float = Field(
        gt=0, description="Smallest effect worth acting on, on the metric's scale."
    )
    sesoi_source: str = Field(description="Where the SESOI comes from (a source or a reason).")
    direction: Literal["> 0", "< 0", "!= 0", "≈ 0"] = Field(
        description="The prediction of the hypothesis (a sign, a difference of either sign, or "
        "no effect beyond the SESOI); it must equal the prediction."
    )
    label: Literal["confirmatory", "exploratory"] = Field(
        description="exploratory when the diagnosed power at the SESOI is below min_power."
    )
    label_reason: str


def label_for(ws: Workspace, power: float) -> str:
    return "exploratory" if power < limits_of(ws).min_power else "confirmatory"


def _metric(ws: Workspace, hid: str) -> str | None:
    """The metric the SESOI of ``hid`` is read on: the estimand's effect measure, else the metric
    of the program's family."""
    estimand = mapping(ws, "estimands").get(hid)
    if estimand and estimand.get("effect_measure"):
        return str(estimand["effect_measure"])
    program = mapping(ws, "programs").get(hid)
    return metric_of(program["family"]) if program else None


def rule_problems(ws: Workspace, hid: str, rule: dict[str, Any] | None) -> list[str]:
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if rule is None:
        return [f"{hid}: it has no decision rule"]
    found: list[str] = []
    if not isinstance(rule.get("sesoi"), int | float) or not rule["sesoi"] > 0:
        found.append(f"{hid}: decision_rule.sesoi must be above zero")
    metric = _metric(ws, hid)
    sesoi = rule.get("sesoi")
    if metric in BOUNDS and isinstance(sesoi, int | float) and sesoi > 0:
        low, high = BOUNDS[metric]
        if not low < sesoi < high:
            found.append(
                f"{hid}: decision_rule.sesoi {sesoi} cannot be reached on {metric}: no data gives "
                f"an estimate at or beyond {low} or {high}; it must lie strictly between them"
            )
    if not str(rule.get("sesoi_source") or "").strip():
        found.append(f"{hid}: decision_rule.sesoi_source is empty; say where the SESOI comes from")
    direction = rule.get("direction")
    prediction = hypothesis["prediction"]
    if direction not in DIRECTIONS:
        found.append(f"{hid}: decision_rule.direction must be one of {', '.join(DIRECTIONS)}")
    elif prediction is not None and direction != prediction:
        found.append(
            f"{hid}: decision_rule.direction {direction} does not agree with the prediction "
            f"{prediction}"
        )
    if rule.get("label") not in LABELS:
        found.append(f"{hid}: decision_rule.label must be confirmatory or exploratory")
    if not str(rule.get("label_reason") or "").strip():
        found.append(f"{hid}: decision_rule.label_reason is empty")
    diagnosis = current_diagnosis(ws, hid)
    if diagnosis is not None and rule.get("label") in LABELS:
        power = diagnosis["power"]["value"]
        must = label_for(ws, power)
        if rule["label"] != must:
            found.append(
                f"{hid}: the label must be {must}: the diagnosed power {power:.3f} at the SESOI "
                f"is {'below' if must == 'exploratory' else 'not below'} "
                f"min_power {limits_of(ws).min_power}"
            )
    return found


def _set(ctx: RunContext, args: RuleArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    rule = args.model_dump(mode="json", exclude={"hypothesis_id"})
    if found := rule_problems(ws, hid, rule):
        return refuse(first(found))
    put(ws, "decision_rules", {**mapping(ws, "decision_rules"), hid: rule})
    result: dict[str, Any] = {"ok": True, "hypothesis_id": hid}
    program = mapping(ws, "programs").get(hid)
    if program is not None:
        result["sesoi_scale"] = metric_words(program["family"])
    return result


def decision_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_decision_rule",
                "Set the decision rule of one hypothesis: the SESOI with its source, the "
                "direction (it must agree with the hypothesis's prediction) and the label. "
                "The label is exploratory exactly when the diagnosed power at the SESOI is below "
                "min_power; a new SESOI needs a new diagnosis. The SESOI is read on the estimand's "
                "effect measure, which is the metric of the program's family (the result names "
                "it); sesoi_source describes the value on that measure, and a bounded metric "
                "refuses a SESOI at or beyond its bounds. Code derives the interpretation "
                "table and the family structure.",
                RuleArgs,
                _set,
                mutates=True,
            ),
            SET_DECISION_RULE.name,
        )
    ]
