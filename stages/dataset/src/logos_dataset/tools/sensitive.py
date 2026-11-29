"""The sensitive attributes tool: the researcher says whether a column that code marked holds a
sensitive attribute of a person. Only a recorded reply of the researcher changes a mark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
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

from logos_dataset.sensitive import answers_of
from logos_dataset.workspace import put

CONFIRM_SENSITIVE = ActionType(name="dataset.confirm_sensitive", group=ActionGroup.pinned)

_SUMMARY = (
    "Ask the researcher whether a column that the object sensitive lists holds a sensitive "
    "attribute of a person. Ask it once for every marked column. Their reply fills the data card; "
    "a column they deny loses its mark, and a column with no reply keeps the code's mark."
)
_EXAMPLE = 'confirm_sensitive(column="Gender", answer="yes")'


class SensitiveArgs(BaseModel):
    column: str
    answer: Literal["yes", "no"] = Field(
        description="yes: the column holds a sensitive attribute of a person (sex or gender, "
        "ethnicity or race, income, health, religion). no: it does not."
    )


@dataclass(frozen=True)
class _Call:
    ws: Workspace
    column: str


def _marks(ws: Workspace) -> dict[str, Any]:
    return dict((ws.get("sensitive") or {}).get("marks", {}))


def _marked(call: _Call) -> str | None:
    if call.column in _marks(call.ws):
        return None
    return f"{call.column} is not a column that code marked as sensitive"


RULES = (
    ToolRule(
        "The column is one that code marked as sensitive.",
        _marked,
        "name a column the object sensitive lists",
    ),
)


def _schema(ws: Workspace) -> dict[str, Any]:
    columns = list(_marks(ws))
    return {
        "type": "object",
        "properties": {
            "column": {"type": "string", **({"enum": columns} if columns else {})},
            "answer": {
                "type": "string",
                "enum": ["yes", "no"],
                "description": "yes: the column holds a sensitive attribute of a person (sex or "
                "gender, ethnicity or race, income, health, religion). no: it does not.",
            },
        },
        "required": ["column", "answer"],
    }


def _confirm_sensitive(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, SensitiveArgs) else SensitiveArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(RULES, _Call(ws, args.column)):
        return observation(found)
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying it
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the mark of code stays",
        }
    answers = {**answers_of(ws), args.column: args.answer == "yes"}
    # The researcher approved this call, so the new version is theirs.
    put(
        ws,
        "sensitive",
        {"marks": _marks(ws), "answers": answers},
        Actor.user,
        answer_ref=answer_ref(),
    )
    return accepted(column=args.column, answer=args.answer)


def sensitive_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_sensitive",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                SensitiveArgs,
                _confirm_sensitive,
                mutates=True,
            ),
            CONFIRM_SENSITIVE.name,
            schema=_schema,
        )
    ]
