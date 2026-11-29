"""Which recipe steps the stage refuses, and the plan requirement of a value a rule rules out."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from logos_tables.checks import level_text
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.recipe import KEEP_WORD, RecipeStep
from pydantic import BaseModel

STEP_KINDS = (
    "set_missing_codes",
    "normalise_text",
    "cast",
    "set_invalid_missing",
    KEEP_WORD,
)
_QUESTION_ROLES = ("outcome", "exposure")
# Steps that can turn a value into missing: a code, a failed check, or a cast that cannot parse.
VALUE_CUTS = ("set_missing_codes", "set_invalid_missing", "cast")
# The steps that cut named values; they never touch a key.
_NAMED_CUTS = ("set_missing_codes", "set_invalid_missing")
# The anomalies a cut or a plan requirement can answer: a failing rule with an authority behind it,
# or a word the file reader took for an empty cell.
CUT_BY = ("validity", TOKEN_ANOMALY)
SUSPECT_CODE = "suspect_code"
#: The source mark of a range whose limits come from the library of kinds in code
#: (``kind_library.py``): code cuts by it only when the kind fits the data and few values fail it,
#: and never a value of an exposure or an outcome.
REGISTRY = "registry"
#: A failing range or levels rule that a codebook states and the researcher has not confirmed: the
#: values stay, the rule is a limit, and a later stage analyses the column both ways.
UNCONFIRMED_RULE = "unconfirmed_rule"
#: The anomaly kind of a failing check whose rule has no source that may cut: a finding, which no
#: recipe step and no plan requirement answers.
PLAUSIBILITY = "plausibility"
#: The anomalies that are a statistical doubt about values, kept and analysed both ways.
SUSPICION_KINDS = (SUSPECT_CODE, "extreme_values")
# The doubts about values that a step which only tidies or casts a column leaves standing.
_VALUES_STAY = (*SUSPICION_KINDS, PLAUSIBILITY, UNCONFIRMED_RULE)
NOT_A_STEP = "cleaning fixes wrong values only: it never selects rows or cuts values this way"
QUESTION_REASON = "cleaning never cuts values of a question variable"
QUESTION_CUT = f"{QUESTION_REASON}: answer the anomaly with record_requirement"
RULE_REASON = "a rule the researcher confirmed rules out these values"
WORD_REASON = "the word is read as no answer in this column"


#: The anomaly id of a plan requirement that names the levels of a question column the question
#: does not place, followed by the column. The map owns it: a new map replaces it.
UNPLACED_PREFIX = "levels:"


class PlanRequirement(BaseModel):
    column: str
    what: str
    reason: str
    anomaly_id: str


def _answer_mismatch(step: RecipeStep, anomaly: Mapping[str, Any]) -> str | None:
    """Why the cited anomaly is not the one this step answers: it concerns no column, or the step
    names no column of it, or the step cannot change what the anomaly is about. A failing rule or a
    word read as missing is answered only by the step that cuts or keeps those values, or by a plan
    requirement; a step that only tidies or casts the column leaves them as they are, and it answers
    no doubt about the values either. A failed-check step cuts by the check of the anomaly it
    cites."""
    columns = anomaly.get("columns") or []
    if not columns:
        return f"anomaly {step.cites} concerns no column: a recipe step answers one of its column"
    if step.column not in columns:
        return (
            f"anomaly {step.cites} concerns {', '.join(columns)}, not {step.column}: cite the "
            f"anomaly of {step.column}"
        )
    if step.kind in ("normalise_text", "cast") and anomaly.get("kind") in CUT_BY:
        return (
            f"anomaly {step.cites} is of kind {anomaly.get('kind')}: {step.kind} leaves those "
            "values as they are, so it cannot answer it; use the step that cuts or keeps them, or "
            "record_requirement"
        )
    if step.kind in ("normalise_text", "cast") and anomaly.get("kind") in _VALUES_STAY:
        return (
            f"anomaly {step.cites} is of kind {anomaly.get('kind')}: {step.kind} changes nothing "
            "about that doubt, so it cannot answer it and the values stay"
        )
    if step.kind == "set_invalid_missing" and step.cites != f"check:{step.check_id}":
        return (
            f"step cuts by check {step.check_id} but cites {step.cites}: cite the anomaly of the "
            "check it cuts by"
        )
    return None


def no_authority(anomaly_id: str, kind: object) -> str:
    """Why an anomaly of ``kind`` cannot justify changing a value."""
    return (
        f"anomaly {anomaly_id} is of kind {kind}, a doubt no researcher has confirmed: the values "
        "stay. Only a failing rule the researcher confirmed with confirm_rule, or their answer to "
        "confirm_codes, can change them"
    )


def named_values(anomaly: Mapping[str, Any]) -> list[str]:
    """The values a missing-code step may name: the word read as missing or the suspect code, as
    the anomaly spells them. A text column matches a code by its spelling, so these are what the
    recipe stores."""
    held = anomaly.get("levels") if anomaly.get("kind") == TOKEN_ANOMALY else [anomaly.get("value")]
    return [str(v) for v in held or [] if v is not None]


def _missing_code_refusal(
    step: RecipeStep, cited: Mapping[str, Any], roles: Mapping[str, str]
) -> str | None:
    """Why a missing-code step cannot answer the anomaly it cites. A failing rule is answered by
    the step that cuts what fails it. Only a word the file reader read as missing or a suspect code
    names a value, and the step names exactly that value. A suspect code of a question variable
    keeps its values."""
    kind = cited.get("kind")
    if kind == "validity":
        return (
            f"anomaly {step.cites} is a failing rule: answer it with set_invalid_missing and the "
            "check_id of that rule, which cuts exactly the values that fail it"
        )
    if kind not in (TOKEN_ANOMALY, SUSPECT_CODE):
        return no_authority(step.cites, kind)
    named = named_values(cited)
    if {level_text(c) for c in step.codes} != {level_text(v) for v in named}:
        return (
            f"anomaly {step.cites} names {', '.join(named) or 'no value'}: a missing-code step "
            "names exactly that, so the values stay"
        )
    if kind == SUSPECT_CODE and roles.get(step.column) in _QUESTION_ROLES:
        return no_authority(step.cites, kind)
    return None


def _kept_word_refusal(step: RecipeStep, cited: Mapping[str, Any]) -> str | None:
    """Why a kept-word step cannot answer the anomaly it cites. A kept word turns cells the file
    reader read as missing into answers, so it answers only a word read as missing and names
    exactly that word, as the file spells it."""
    if cited.get("kind") != TOKEN_ANOMALY:
        return (
            f"anomaly {step.cites} is of kind {cited.get('kind')}: keep_word_as_level answers only "
            f"a {TOKEN_ANOMALY} anomaly, so no cell changes"
        )
    named = named_values(cited)
    if set(step.codes) != set(named) or not step.codes:
        return (
            f"anomaly {step.cites} names {', '.join(named) or 'no word'}: a kept-word step names "
            "exactly that word, so the cells stay missing"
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
        return NOT_A_STEP
    if step.cites not in anomaly_ids:
        return f"anomaly {step.cites} does not exist"
    if anomalies:
        cited = anomalies.get(step.cites, {})
        if mismatch := _answer_mismatch(step, cited):
            return mismatch
        if cited and step.kind == "set_invalid_missing" and cited.get("kind") != "validity":
            return no_authority(step.cites, cited.get("kind"))
        if (
            cited
            and step.kind == "set_missing_codes"
            and (reason := _missing_code_refusal(step, cited, roles))
        ):
            return reason
        if cited and step.kind == KEEP_WORD and (reason := _kept_word_refusal(step, cited)):
            return reason
    if step.kind in _NAMED_CUTS and roles.get(step.column) == "key":
        return f"{step.column} is a key: its values are never set to missing; correct the rule"
    if step.kind in VALUE_CUTS and roles.get(step.column) in _QUESTION_ROLES:
        return QUESTION_CUT
    return None
