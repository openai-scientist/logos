"""The survey design tool: the researcher says whether a column is a weight, a cluster or a
stratum. Code flags the candidates from names and values; only a recorded reply of the researcher
becomes the design of the data card, so the agent cannot set a design alone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_ref,
    answered_by,
    current_workspace,
)
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset import screen
from logos_dataset.workspace import (
    DESIGN_ROLES,
    PRIMARY,
    dictionary_of,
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


_SUMMARY = (
    "Ask the researcher whether a column is the weight, the cluster or the stratum of the survey "
    "design, or none of them. Ask it for every column that the profile flags possible_weight, "
    "possible_cluster or possible_strata. Their reply fills the survey design of the data card; "
    "until then analyses do not use the column as part of the design and the card names the "
    "column in its gaps."
)
_EXAMPLE = 'set_survey_design(column="Pay", role="weight")'


@dataclass(frozen=True)
class _Call:
    ws: Workspace
    column: str
    role: str


def _listed(call: _Call) -> str | None:
    if row_of(call.ws, call.column) is not None:
        return None
    return f"{call.column} is not in the dictionary"


def _numeric_weight(call: _Call) -> str | None:
    row = row_of(call.ws, call.column)
    if call.role != "weight" or row is None or row.get("measure") in NUMERIC_MEASURES:
        return None
    return (
        f"{call.column} is not a scale variable or a count; a weight is a number that is not a code"
    )


def _one_each(call: _Call) -> str | None:
    answers = survey_answers(call.ws)
    taken = {r: c for c, r in answers.items() if r in DESIGN_ROLES and c != call.column}
    if call.role not in taken:
        return None
    return (
        f"the design already has {taken[call.role]} as its {call.role}; answer none for it "
        "first if it is not"
    )


RULES = (
    ToolRule(
        "The column is a column of the dictionary.",
        _listed,
        "name a column of the dictionary",
    ),
    ToolRule(
        "A weight is a scale variable or a count, a number that is not a code.",
        _numeric_weight,
        "name a numeric column for the weight, or answer none",
    ),
    ToolRule(
        "A design has one weight, one cluster and one stratum; a second column of the same role "
        "is refused until the first is answered none.",
        _one_each,
        "answer none for the column that holds the role now, then set the new one",
    ),
)


def _schema(ws: Workspace) -> dict[str, Any]:
    columns = [r["column"] for r in dictionary_of(ws)]
    return {
        "type": "object",
        "properties": {
            "column": {"type": "string", **({"enum": columns} if columns else {})},
            "role": {
                "type": "string",
                "enum": [*DESIGN_ROLES, "none"],
                "description": "What the column is in the sampling design of the survey: its "
                "weight, the cluster (primary sampling unit) a row was drawn in, its stratum, "
                "or none of them.",
            },
        },
        "required": ["column", "role"],
    }


def _set_survey_design(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, DesignArgs) else DesignArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(RULES, _Call(ws, args.column, args.role)):
        return observation(found)
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying it
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the survey design stays as it was",
        }
    answers = {**survey_answers(ws), args.column: args.role}
    # The researcher approved this call, so the new version is theirs.
    put(
        ws,
        "survey_design",
        {"source_id": PRIMARY, "answers": answers},
        Actor.user,
        answer_ref=answer_ref(),
    )
    screen.defer(ws)  # a cluster is a grouping the screening reads
    return accepted(column=args.column, role=args.role)


def design_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_survey_design",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                DesignArgs,
                _set_survey_design,
                mutates=True,
            ),
            SET_SURVEY_DESIGN.name,
            schema=_schema,
        )
    ]
