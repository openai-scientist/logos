"""Which recipe steps the stage refuses, and the plan requirement a refusal leaves."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from logos_tables.recipe import DROP_DUPLICATES, RecipeStep
from pydantic import BaseModel

STEP_KINDS = ("set_missing_codes", "normalise_text", "cast", "set_invalid_missing", DROP_DUPLICATES)
DUPLICATE_ANOMALY = "duplicate_rows"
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


def duplicate_step(key_column: str) -> RecipeStep:
    """The step that drops rows equal to an earlier row in every column; code writes it."""
    return RecipeStep(kind=DROP_DUPLICATES, column=key_column, cites=DUPLICATE_ANOMALY)


def recipe_refusal(
    step: RecipeStep, anomaly_ids: Collection[str], roles: Mapping[str, str]
) -> str | None:
    """The reason a step is not allowed, or None."""
    if step.kind not in STEP_KINDS:
        return _PLAN_CHOICE
    if step.cites not in anomaly_ids:
        return f"anomaly {step.cites} does not exist"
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
