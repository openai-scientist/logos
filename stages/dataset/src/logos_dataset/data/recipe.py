"""Which recipe steps the stage refuses, and the plan requirement a refusal leaves."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from logos_tables.recipe import DROP_DUPLICATES, KEEP_WORD, RecipeStep
from pydantic import BaseModel

STEP_KINDS = (
    "set_missing_codes",
    "normalise_text",
    "cast",
    "set_invalid_missing",
    KEEP_WORD,
    DROP_DUPLICATES,
)
_QUESTION_ROLES = ("outcome", "exposure")
# Steps that can turn a value into missing: a code, a failed check, or a cast that cannot parse.
_VALUE_CUTS = ("set_missing_codes", "set_invalid_missing", "cast")
_PLAN_CHOICE = "selecting rows or cutting values is a plan choice, recorded as a plan requirement"
_QUESTION_CUT = "cleaning never cuts values of a question variable; recorded as a plan requirement"


class PlanRequirement(BaseModel):
    column: str
    what: str
    reason: str
    anomaly_id: str


def _float(text: object) -> float | None:
    try:
        return float(str(text))
    except ValueError:
        return None


def _answer_mismatch(step: RecipeStep, anomaly: Mapping[str, Any]) -> str | None:
    """Why the cited anomaly is not the one this step answers: the step names no column of it, or
    it lists codes that leave out the value of a suspect_code anomaly."""
    columns = anomaly.get("columns") or []
    if columns and step.column not in columns:
        return (
            f"anomaly {step.cites} concerns {', '.join(columns)}, not {step.column}: cite the "
            f"anomaly of {step.column}"
        )
    if anomaly.get("kind") == "suspect_code" and step.kind == "set_missing_codes":
        value = _float(anomaly.get("value"))
        if value is None or value not in {_float(c) for c in step.codes}:
            return (
                f"anomaly {step.cites} is the value {anomaly.get('value')}: a set_missing_codes "
                "step that answers it lists that value among its codes"
            )
    return None


def recipe_refusal(
    step: RecipeStep,
    anomaly_ids: Collection[str],
    roles: Mapping[str, str],
    anomalies: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """The reason a step is not allowed, or None. ``anomalies`` (by id) lets the step be checked
    against the anomaly it cites."""
    if step.kind not in STEP_KINDS:
        return _PLAN_CHOICE
    if step.cites not in anomaly_ids:
        return f"anomaly {step.cites} does not exist"
    if anomalies and (mismatch := _answer_mismatch(step, anomalies.get(step.cites, {}))):
        return mismatch
    if step.kind in _VALUE_CUTS and roles.get(step.column) in _QUESTION_ROLES:
        return _QUESTION_CUT
    return None


def refusal_requirement(step: RecipeStep, reason: str) -> PlanRequirement | None:
    """The plan requirement to store for a refusal that is a plan choice; None for others."""
    if reason not in (_PLAN_CHOICE, _QUESTION_CUT):
        return None
    return PlanRequirement(
        column=step.column,
        what=f"{step.kind} on {step.column}",
        reason=reason,
        anomaly_id=step.cites,
    )
