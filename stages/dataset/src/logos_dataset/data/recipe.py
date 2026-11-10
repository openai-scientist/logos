"""Which recipe steps the stage refuses, and the plan requirement of a value a rule rules out."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from logos_tables.masks import TOKEN_ANOMALY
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
# The steps that name the values they cut, and the anomalies that can justify them: a failing rule
# with an authority behind it, or a word the file reader took for an empty cell.
_NAMED_CUTS = ("set_missing_codes", "set_invalid_missing")
CUT_BY = ("validity", TOKEN_ANOMALY)
NOT_A_STEP = "cleaning fixes wrong values only: it never selects rows or cuts values this way"
QUESTION_REASON = "cleaning never cuts values of a question variable"
QUESTION_CUT = f"{QUESTION_REASON}: answer the anomaly with record_requirement"
RULE_REASON = "a rule from a codebook or the researcher rules out these values"


class PlanRequirement(BaseModel):
    column: str
    what: str
    reason: str
    anomaly_id: str


def _answer_mismatch(step: RecipeStep, anomaly: Mapping[str, Any]) -> str | None:
    """Why the cited anomaly is not the one this step answers: the step names no column of it."""
    columns = anomaly.get("columns") or []
    if columns and step.column not in columns:
        return (
            f"anomaly {step.cites} concerns {', '.join(columns)}, not {step.column}: cite the "
            f"anomaly of {step.column}"
        )
    return None


def no_authority(anomaly_id: str, kind: object) -> str:
    """Why an anomaly of ``kind`` cannot justify changing a value."""
    return (
        f"anomaly {anomaly_id} is of kind {kind}, a doubt no codebook or researcher backs: the "
        "values stay. Only a failing rule marked codebook, or one the researcher confirmed with "
        "confirm_rule, can change them"
    )


def recipe_refusal(
    step: RecipeStep,
    anomaly_ids: Collection[str],
    roles: Mapping[str, str],
    anomalies: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """The reason a step is not allowed, or None. ``anomalies`` (by id) lets the step be checked
    against the anomaly it cites."""
    if step.kind not in STEP_KINDS:
        return NOT_A_STEP
    if step.cites not in anomaly_ids:
        return f"anomaly {step.cites} does not exist"
    if anomalies:
        cited = anomalies.get(step.cites, {})
        if mismatch := _answer_mismatch(step, cited):
            return mismatch
        if step.kind in _NAMED_CUTS and cited and cited.get("kind") not in CUT_BY:
            return no_authority(step.cites, cited.get("kind"))
    if step.kind in _VALUE_CUTS and roles.get(step.column) in _QUESTION_ROLES:
        return QUESTION_CUT
    return None
