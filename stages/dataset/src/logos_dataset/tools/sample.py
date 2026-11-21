"""The tool that shows a model a few data rows of public data on the cloud (see
``logos_dataset.sample``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import describe, observation, violations
from pydantic import BaseModel

from logos_dataset import sample
from logos_dataset.tools.common import enum_of
from logos_dataset.workspace import limits_of

READ_SAMPLE = ActionType(name="dataset.read_sample", group=ActionGroup.read_compute)

_SUMMARY = (
    "Read a few rows of the exploration part of the data, to see how the cells are written. It "
    "works only for public data that are already on the platform; for any other data it refuses "
    "and you use the aggregates of the data card. A row you read is never copied into a file "
    "that is published."
)
_EXAMPLE = 'read_sample(columns=["Employment", "RemoteWork"], rows=5)'


class ReadSampleArgs(BaseModel):
    columns: list[str]
    rows: int = 5


def _schema(ws: Workspace) -> dict[str, Any]:
    columns: dict[str, Any] = {"type": "string"}
    enum_of(columns, sample.readable_columns(ws))
    return {
        "type": "object",
        "properties": {
            "columns": {"type": "array", "items": columns, "minItems": 1},
            "rows": {
                "type": "integer",
                "minimum": 1,
                "maximum": max(1, limits_of(ws).public_sample_rows),
            },
        },
        "required": ["columns"],
    }


def _read_sample(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, ReadSampleArgs) else ReadSampleArgs.model_validate(args)
    ws = current_workspace()
    found = violations(sample.RULES, sample.Call(ws, given.columns, given.rows))
    if found:
        return observation(found)
    shown = sample.rows_of(ctx, ws, given.columns, given.rows)
    sample.remember(ws, shown)
    return {"ok": True, "check": "accepted", "rows": shown}


def sample_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "read_sample",
                describe(_SUMMARY, sample.RULES, [_EXAMPLE]),
                ReadSampleArgs,
                _read_sample,
                mutates=True,
            ),
            READ_SAMPLE.name,
            schema=_schema,
        )
    ]
