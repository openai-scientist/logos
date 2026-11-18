"""set_program: the registry family row that analyses a hypothesis.

Analyst-written code is not available: when no family fits, the agent says so with
``cannot_repair``. Code builds every field of the row that needs no judgment."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import AnalysisFamily, Fallback, RowFilter, Transform
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, ledger, programs, releases
from logos_experiment_design.programs import fixed_variables
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import mapping, put

SET_PROGRAM = ActionType(name="experiment_design.set_program", group=ActionGroup.object_drafting)


class Choice(BaseModel):
    """The parts of a program that need judgment; also the overrides of a robustness fork."""

    family: AnalysisFamily = Field(description="A registry family that fits the variables.")
    covariates: list[str] = Field(
        default_factory=list,
        description="Adjustment variables. For a causal claim they equal the adjustment set; for "
        "any other claim they equal the default covariates code chose (the hypothesis's "
        "covariates in the workspace) and the added_covariates; less the waived_covariates.",
    )
    reference_level: str | None = Field(
        None, description="The exposure level the effect is measured against."
    )
    event_level: str | None = Field(None, description="The outcome level counted as the event.")
    population: list[RowFilter] = Field(
        default_factory=list,
        description="Rows kept: each filter gives levels or a numeric min and max. Every plan "
        "requirement of the snapshot on a program variable that is no outcome is a filter; a "
        "requirement on an outcome never is. Every population requirement of the question map "
        "is a filter on its column.",
    )
    transforms: list[Transform] = Field(default_factory=list)
    fallbacks: list[Fallback] = Field(
        default_factory=list,
        description="Logistic, ordinal and multinomial regression declare a not_converged "
        "fallback when another family fits. A fallback never names the program's own family.",
    )


class TailChoice(BaseModel):
    """How the plan handles a heavy-tailed numeric variable it keeps on its raw scale."""

    variable: str = Field(min_length=1)
    reason: str = Field(
        min_length=1,
        description="Why the variable stays on its raw scale and what that means for the "
        "estimate (for example, the mean difference is dominated by the largest values).",
    )


class Waiver(BaseModel):
    """A covariate of the adjustment set that the program leaves out because the researcher said
    so."""

    name: str = Field(min_length=1)
    reason: str = Field(
        min_length=1,
        description="The researcher's own words that ask for it, quoted (four consecutive words, "
        "or all of them when they are shorter), and what they asked.",
    )


class ProgramArgs(Choice):
    hypothesis_id: str
    tail_choices: list[TailChoice] = Field(
        default_factory=list,
        description="One entry for each heavy-tailed numeric exposure or outcome that no log "
        "transform changes. Code names such a variable when the diagnosis shows its tail.",
    )
    waived_covariates: list[Waiver] = Field(
        default_factory=list,
        description="Covariates of the adjustment set that the program leaves out. Code accepts "
        "an entry only when the researcher typed a refusal in this stage and the reason quotes "
        "it. The plan records each one as a limitation, and the actor is the researcher.",
    )
    added_covariates: list[Waiver] = Field(
        default_factory=list,
        description="Columns the program adds to the default covariates of a claim that is not "
        "causal. Code accepts an entry only when the researcher typed a request in this stage, the "
        "reason quotes it and the column is measured before the exposure and is no key. The plan "
        "records each one as a limitation, and the actor is the researcher.",
    )
    waived_units: list[Waiver] = Field(
        default_factory=list,
        description="Columns the snapshot flags as recorded in another unit in some rows that the "
        "program keeps with those rows. Code accepts an entry only when the researcher typed a "
        "refusal in this stage and the reason quotes it. The plan records each one as a "
        "limitation.",
    )
    outcome: str | None = Field(
        None,
        description="Only for a score a transform makes from the estimand's outcome (for "
        "example JobSat_score from JobSat with scale_mean); default the estimand's outcome.",
    )


def constant_covariate_problems(hid: str, program: dict[str, Any]) -> list[str]:
    """A covariate that a population filter holds at one value adjusts for nothing, while the plan
    says the estimate is adjusted for it. The restriction itself conditions on the variable, so
    the covariate leaves the program and the adjustment set keeps the node."""
    constant = sorted(fixed_variables(program) & set(program.get("covariates") or []))
    return [
        f"{hid}: covariate {name} has one value after the population filter on {name}, so it "
        "adjusts for nothing. Remove it from the covariates: the filter already holds it fixed, "
        "and the adjustment set of a causal claim may keep it"
        for name in constant
    ]


def _set(ctx: RunContext, args: ProgramArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    if hid not in mapping(ws, "estimands"):
        return refuse("define the estimands first; the program takes its variables from them")
    choice = args.model_dump(
        mode="json",
        exclude={
            "hypothesis_id",
            "tail_choices",
            "waived_covariates",
            "added_covariates",
            "waived_units",
        },
    )
    waived = {w.name: w.reason for w in args.waived_covariates}
    if found := programs.waiver_problems(ws, hid, waived):
        return refuse(first(found))
    added = {w.name: w.reason for w in args.added_covariates}
    if found := covariates.addition_problems(ws, hid, added):
        return refuse(first(found))
    unit_waived = {w.name: w.reason for w in args.waived_units}
    if found := programs.unit_waiver_problems(ws, hid, unit_waived):
        return refuse(first(found))
    row = programs.build(ws, hid, choice)
    if found := (
        releases.level_problems(ws, hid, row)
        or programs.problems(ws, hid, row, unit_waived)
        or programs.measure_problems(ws, hid, row)
        or constant_covariate_problems(hid, row)
    ):
        return refuse(first(found))
    put(ws, "programs", {**mapping(ws, "programs"), hid: row})
    if waived != programs.waived_of(ws, hid):
        kept = {k: v for k, v in mapping(ws, "waivers").items() if k != hid}
        put(ws, "waivers", {**kept, **({hid: waived} if waived else {})})
    if added != covariates.added_of(ws, hid):
        kept = {k: v for k, v in mapping(ws, covariates.ADDITIONS).items() if k != hid}
        put(ws, covariates.ADDITIONS, {**kept, **({hid: added} if added else {})})
    if unit_waived != programs.unit_waived_of(ws, hid):
        kept = {k: v for k, v in mapping(ws, "unit_waivers").items() if k != hid}
        put(ws, "unit_waivers", {**kept, **({hid: unit_waived} if unit_waived else {})})
    if args.tail_choices:
        kept = {c.variable: c.reason for c in args.tail_choices}
        put(ws, "tail_choices", {**mapping(ws, "tail_choices"), hid: kept})
    ledger.sync(ws, hid)
    return {"ok": True, "program": row["experiment_id"], "rows": row["rows"]}


def program_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_program",
                "Set the registry family that analyses a hypothesis, with its covariates, "
                "reference level, population filters, transforms and fallbacks. Code takes the "
                "exposure and outcome from the estimand and sets the rest of the row. The family "
                "must produce the estimand's effect_measure. Families that need a number as the "
                "outcome refuse a rated (ordinal or nominal) column: add a scale_mean transform "
                "that makes a score. Name a level only after show_levels released it. "
                "A covariate the claim adjusts for stays in the program unless the researcher "
                "typed a refusal in this stage that asks to drop it: then pass "
                "waived_covariates with {name, reason} quoting their words. "
                "A column code did not choose joins a claim that is not causal only when the "
                "researcher typed a request in this stage that asks for it: then pass "
                "added_covariates with {name, reason} quoting their words. "
                "A column the snapshot flags as recorded in another unit in some rows needs a "
                "population filter on its context column that leaves those rows out, or a "
                "typed refusal of the researcher passed in waived_units. "
                "When no family fits, call cannot_repair.",
                ProgramArgs,
                _set,
                mutates=True,
            ),
            SET_PROGRAM.name,
        )
    ]
