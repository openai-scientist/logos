"""The estimand of a hypothesis: its parts, its check, and how a reply of the researcher to the
comparison question changes it. Code writes every estimand."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_engine.harness import (
    Actor,
    Workspace,
)
from pydantic import BaseModel, Field

from logos_experiment_design import answer_findings
from logos_experiment_design.families import EFFECT_MEASURES
from logos_experiment_design.programs import ordered_numbers
from logos_experiment_design.releases import label_problems
from logos_experiment_design.tools.common import first
from logos_experiment_design.workspace import (
    digest,
    hypothesis_of,
    mapping,
    put,
    variables_of,
    word_labels,
)

PER_UNIT = "per unit"
#: The workspace object that holds the researcher's reply of ask_comparison.
COMPARISON_KEY = "comparison"
#: The five strategies of ICH E9 R1 for an event after the exposure, and the value for a table that
#: records none (a single-wave table seldom does); its note gives the reason.
STRATEGIES = (
    "treatment_policy",
    "hypothetical",
    "composite_variable",
    "while_on_treatment",
    "principal_stratum",
)
NO_EVENT = "no_event_recorded"


class ExposureArgs(BaseModel):
    variable: str = Field(description="The exposure column of the dictionary.")
    contrast: list[str] | Literal["per unit"] = Field(
        description="[reference level, comparison level] of the exposure, or 'per unit' for a "
        "one-unit change of a numeric exposure."
    )


class OutcomeArgs(BaseModel):
    variable: str = Field(description="The outcome column of the dictionary.")
    transform: Literal["log"] | None = Field(
        None, description="'log' when the outcome is analysed on the log scale."
    )


class IntercurrentArgs(BaseModel):
    strategy: str = Field(
        description=f"One of: {', '.join(STRATEGIES)}; or {NO_EVENT} when the table records no "
        "event after the exposure (the note then gives the reason)."
    )
    note: str = Field(description="Which events are meant, in words; the reason for no_event.")


class EstimandArgs(BaseModel):
    hypothesis_id: str
    effect_measure: str = Field(
        description="The metric of the one number that summarises the effect, and so the scale of "
        f"the SESOI. One of: {', '.join(EFFECT_MEASURES)}. The program's family must produce it."
    )
    population: str = Field(description="Who the estimand is about, in words.")
    exposure: ExposureArgs
    outcome: OutcomeArgs
    intercurrent: IntercurrentArgs
    summary_measure: str = Field(
        description="The one number that summarises the effect, in words; it describes the "
        "effect_measure."
    )


def _body(e: EstimandArgs) -> dict[str, Any]:
    return e.model_dump(mode="json", exclude={"hypothesis_id"})


def reply_of(ws: Workspace, hid: str) -> dict[str, Any]:
    """What the researcher's reply of ask_comparison gave for ``hid``: ``variable``, ``contrast``
    (None when the reply gave none) and ``unread``, the parts of the reply that
    code could not read."""
    return (mapping(ws, COMPARISON_KEY).get("hypotheses") or {}).get(hid) or {}


def effective_estimands(
    ws: Workspace, estimands: list[EstimandArgs]
) -> tuple[list[EstimandArgs], dict[str, list[str]]]:
    """The estimands with the researcher's reply of ask_comparison applied: a comparison that code
    could read replaces the contrast the agent proposed. A reply that
    code could not read, or that breaks the estimand (another exposure, levels the table does not
    have), keeps the agent's proposal and gives one finding text; the second item of the result
    lists them by hypothesis."""
    found: dict[str, list[str]] = {}
    result: list[EstimandArgs] = []
    for e in estimands:
        reply = reply_of(ws, e.hypothesis_id)
        notes = list(reply.get("unread") or [])
        contrast = reply.get("contrast")
        if contrast is not None:
            candidate = e.model_copy(
                update={"exposure": e.exposure.model_copy(update={"contrast": contrast})}
            )
            new = set(estimand_problems(ws, e.hypothesis_id, _body(candidate))) - set(
                estimand_problems(ws, e.hypothesis_id, _body(e))
            )
            if e.exposure.variable != reply.get("variable"):
                notes.append(
                    f"the reply is about {reply.get('variable')} and the estimand about "
                    f"{e.exposure.variable}"
                )
            elif new:
                notes.append(f"the comparison does not fit the estimand: {first(sorted(new))}")
            else:
                e = candidate
        if notes:
            found[e.hypothesis_id] = notes
        result.append(e)
    return result, found


def _unreachable(ws: Workspace, hypothesis: dict[str, Any], measure: str) -> str | None:
    """Why no program of ``hypothesis`` can estimate ``measure``: no family fitting its outcome
    and exposure estimates it, or, for a causal claim that names covariates, none that does
    adjusts for them. None when one can, or when the fitting families are not known."""
    options = (ws.get("measures") or {}).get(hypothesis["id"])
    if options is None:
        return None
    adjusted = hypothesis.get("claim_type") == "causal" and bool(hypothesis.get("covariates"))
    words = bool(word_labels(ws, hypothesis["outcome"][0])) if hypothesis.get("outcome") else False
    usable = {
        m: [
            o
            for o in found
            if (o["adjusts_for_covariates"] or not adjusted)
            and not (words and o["outcome_transform"] == "scale_mean")
        ]
        for m, found in options.items()
    }
    usable = {m: found for m, found in usable.items() if found}
    if measure in usable:
        return None
    adjusting = " that adjusts for the covariates" if adjusted else ""
    choices = "; ".join(
        f"{m} ({', '.join(_family_text(o) for o in found)})" for m, found in usable.items()
    )
    return (
        f"no family{adjusting} that fits the outcome and exposure estimates {measure}; the "
        f"measures a program can estimate are: {choices or 'none'}"
    )


def _family_text(option: dict[str, Any]) -> str:
    transform = option["outcome_transform"]
    return f"{option['family']} after a {transform} transform" if transform else option["family"]


def estimand_problems(ws: Workspace, hid: str, estimand: dict[str, Any] | None) -> list[str]:
    """What is missing or wrong in the estimand of ``hid``."""
    hypothesis = hypothesis_of(ws, hid)
    if estimand is None:
        return [f"{hid}: it has no estimand"]
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    known = variables_of(ws)
    found: list[str] = []
    for field in ("population", "summary_measure"):
        if not str(estimand.get(field) or "").strip():
            found.append(f"{hid}: estimand.{field} is empty")
    intercurrent = estimand.get("intercurrent") or {}
    if not str(intercurrent.get("note") or "").strip():
        found.append(f"{hid}: estimand.intercurrent.note is empty")
    if intercurrent.get("strategy") not in (*STRATEGIES, NO_EVENT):
        found.append(
            f"{hid}: estimand.intercurrent.strategy {intercurrent.get('strategy')!r} is not one "
            f"of {', '.join(STRATEGIES)}, or {NO_EVENT} with the reason in the note"
        )
    measure = estimand.get("effect_measure")
    if measure not in EFFECT_MEASURES:
        found.append(
            f"{hid}: estimand.effect_measure {measure!r} is not one of {', '.join(EFFECT_MEASURES)}"
        )
    elif problem := _unreachable(ws, hypothesis, measure):
        found.append(f"{hid}: {problem}")
    exposure, outcome = estimand.get("exposure") or {}, estimand.get("outcome") or {}
    contrast = exposure.get("contrast")
    variable = exposure.get("variable")
    row = known.get(variable) or {}
    scale = row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES
    pair = (
        isinstance(contrast, list)
        and len(contrast) == 2
        and all(str(c).strip() for c in contrast)
        and contrast[0] != contrast[1]
    )
    # an ordered scale of numbers is read either per one step over every level or as two levels
    ordered = variable in known and not scale and ordered_numbers(ws, variable)
    if variable in known and scale and contrast != PER_UNIT:
        found.append(
            f"{hid}: {variable} is a numeric scale, so estimand.exposure.contrast is 'per unit'"
        )
    elif ordered and contrast != PER_UNIT and not pair:
        found.append(
            f"{hid}: {variable} is an ordered scale of numbers, so estimand.exposure.contrast is "
            "'per unit' (one step over every level) or a pair of two different levels "
            "[reference, comparison]"
        )
    elif variable in known and not scale and not ordered and not pair:
        found.append(
            f"{hid}: {variable} is categorical, so estimand.exposure.contrast is a pair of two "
            "different levels [reference, comparison], not 'per unit'"
        )
    elif variable not in known and contrast != PER_UNIT and not pair:
        found.append(
            f"{hid}: estimand.exposure.contrast is a pair of two different levels or 'per unit'"
        )
    if pair and not scale and variable in known:
        found += label_problems(ws, hid, variable, "estimand.exposure.contrast", contrast)
    for role, part in (("exposure", exposure), ("outcome", outcome)):
        variable = part.get("variable")
        if not variable:
            found.append(f"{hid}: estimand.{role}.variable is empty")
        elif variable not in known:
            found.append(f"{hid}: estimand.{role}.variable {variable} is not in the dictionary")
        elif variable not in hypothesis[role]:
            found.append(
                f"{hid}: estimand.{role}.variable {variable} is not the {role} of the hypothesis "
                f"({', '.join(hypothesis[role])})"
            )
    return found


def record_findings(ws: Workspace, hids: list[str], notes: dict[str, list[str]]) -> None:
    """The reply texts that code could not use, one finding each; an earlier set goes."""
    for hid in hids:
        found = [
            {
                "kind": "comparison",
                "text": f"The researcher's reply on whom to compare could not be used: {why}; "
                "the agent's proposal stands.",
            }
            for why in notes.get(hid, [])
        ]
        answer_findings.replace(ws, hid, "comparison", found)


def reapply_replies(ws: Workspace) -> None:
    """Apply the reply of ask_comparison to estimands defined before it: the researcher's own words
    replace the proposal, and an approval of the estimands as they stood carries over."""
    stored = mapping(ws, "estimands")
    if not stored:
        return
    old = [EstimandArgs(hypothesis_id=hid, **body) for hid, body in stored.items()]
    effective, notes = effective_estimands(ws, old)
    record_findings(ws, list(stored), notes)
    changed = {e.hypothesis_id: _body(e) for e in effective}
    approved = ws.get("estimand_approval") == digest(stored)
    put(ws, "estimands", changed, Actor.code)
    if approved:
        put(ws, "estimand_approval", digest(changed), Actor.code)
