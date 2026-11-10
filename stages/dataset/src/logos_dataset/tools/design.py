"""The survey design tool: the researcher says whether a column is a weight, a cluster or a
stratum. Code flags the candidates from names and values; only a recorded reply of the researcher
becomes the design of the data card, so the agent cannot set a design alone."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from pydantic import BaseModel, Field

from logos_dataset.tools.common import refuse
from logos_dataset.workspace import (
    DESIGN_ROLES,
    PRIMARY,
    put,
    row_of,
    survey_answers,
)

SET_SURVEY_DESIGN = ActionType(
    name="dataset.set_survey_design", group=ActionGroup.content_judgment, floor=Level.must_ask
)


class DesignArgs(BaseModel):
    column: str
    role: Literal["weight", "cluster", "strata", "none"] = Field(
        description="What the column is in the sampling design of the survey: its weight, the "
        "cluster (primary sampling unit) a row was drawn in, its stratum, or none of them."
    )


def _design_refusal(ws: Any, args: DesignArgs) -> str | None:
    row = row_of(ws, args.column)
    if row is None:
        return f"{args.column} is not in the dictionary"
    if args.role == "weight" and row.get("measure") not in NUMERIC_MEASURES:
        return (
            f"{args.column} is not a scale variable or a count; a weight is a number that is "
            "not a code"
        )
    taken = {r: c for c, r in survey_answers(ws).items() if r in DESIGN_ROLES and c != args.column}
    if args.role in taken:
        return (
            f"the design already has {taken[args.role]} as its {args.role}; answer none for it "
            "first if it is not"
        )
    return None


def _set_survey_design(ctx: RunContext, args: DesignArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _design_refusal(ws, args):
        return refuse(reason)
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying it
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the survey design stays as it was",
        }
    answers = {**survey_answers(ws), args.column: args.role}
    # The researcher approved this call, so the new version is theirs.
    put(ws, "survey_design", {"source_id": PRIMARY, "answers": answers}, Actor.user)
    return {"ok": True, "column": args.column, "role": args.role}


def design_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_survey_design",
                "Ask the researcher whether a column is the weight, the cluster or the stratum "
                "of the survey design, or none of them. Ask it for every column that the "
                "profile flags possible_weight, possible_cluster or possible_strata. Their "
                "reply fills the survey design of the data card; until then analyses do not use "
                "the column as part of the design and the card names the column in its gaps.",
                DesignArgs,
                _set_survey_design,
                mutates=True,
            ),
            SET_SURVEY_DESIGN.name,
        )
    ]
