"""The tool that undoes a change code made by the limits of a column's kind (see
``logos_dataset.kinds``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import kinds

UNDO_KIND_FIX = ActionType(name="dataset.undo_kind_fix", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Undo a change code made by itself: the values of a column that lay outside the limits of its "
    "kind (an age above what any person lived) were set to missing. Call it when the researcher "
    "asks for it. The values come back and the check stays as a reading; the values that fail it "
    "become a finding."
)
_EXAMPLE = 'undo_kind_fix(column="Age")'


class UndoArgs(BaseModel):
    column: str


@dataclass(frozen=True)
class _Call:
    ws: Workspace
    column: str


def _changed(call: _Call) -> str | None:
    open_ = kinds.undoable(call.ws)
    if call.column in open_:
        return None
    listed = ", ".join(open_) or "none"
    return f"code changed no value of {call.column}; the columns it changed are: {listed}"


RULES = (
    ToolRule(
        "The column is one whose values code changed by the limits of its kind.",
        _changed,
        "name a column code changed, or leave the values as they are",
    ),
)


def _schema(ws: Workspace) -> dict[str, Any]:
    columns = kinds.undoable(ws)
    return {
        "type": "object",
        "properties": {
            "column": {"type": "string", **({"enum": columns} if columns else {})},
        },
        "required": ["column"],
    }


def _undo(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, UndoArgs) else UndoArgs.model_validate(args)
    ws = current_workspace()
    found = violations(RULES, _Call(ws, given.column))
    if found:
        return observation(found)
    kinds.undo(ctx, ws, given.column)
    return accepted(undone=given.column)


def kind_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "undo_kind_fix",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                UndoArgs,
                _undo,
                mutates=True,
            ),
            UNDO_KIND_FIX.name,
            schema=_schema,
        )
    ]
