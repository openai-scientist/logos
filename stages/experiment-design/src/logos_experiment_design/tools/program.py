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

from logos_experiment_design import programs, releases
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.workspace import mapping, put

SET_PROGRAM = ActionType(name="experiment_design.set_program", group=ActionGroup.object_drafting)


class Choice(BaseModel):
    """The parts of a program that need judgment; also the overrides of a robustness fork."""

    family: AnalysisFamily = Field(description="A registry family that fits the variables.")
    covariates: list[str] = Field(
        default_factory=list,
        description="Adjustment variables. For a causal claim they equal the adjustment set.",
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
        "fallback.",
    )


class ProgramArgs(Choice):
    hypothesis_id: str
    outcome: str | None = Field(
        None,
        description="Only for a score a transform makes from the estimand's outcome (for "
        "example JobSat_score from JobSat with scale_mean); default the estimand's outcome.",
    )


def _set(ctx: RunContext, args: ProgramArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    if hid not in mapping(ws, "estimands"):
        return refuse("define the estimands first; the program takes its variables from them")
    choice = args.model_dump(mode="json", exclude={"hypothesis_id"})
    row = programs.build(ws, hid, choice)
    if found := (
        releases.level_problems(ws, hid, row)
        or programs.problems(ws, hid, row)
        or programs.measure_problems(ws, hid, row)
    ):
        return refuse(first(found))
    put(ws, "programs", {**mapping(ws, "programs"), hid: row})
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
                "When no family fits, call cannot_repair.",
                ProgramArgs,
                _set,
                mutates=True,
            ),
            SET_PROGRAM.name,
        )
    ]
