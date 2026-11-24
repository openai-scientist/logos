"""The tool that codes ordered text labels as numbers (see ``logos_dataset.orders``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import orders

ENCODE_ORDER = ActionType(name="dataset.encode_order", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Code the text labels of a column of the question as numbers, lowest first, so the column can "
    "be read as a number: 'Less than 1 year' = 0.5, '1' = 1, 'More than 50 years' = 50. The "
    "coding is a proposal on the data card until the researcher confirms it; the values of the "
    "column do not change."
)
_EXAMPLE = (
    'encode_order(column="YearsCodePro", labels=[{"label": "Less than 1 year", "value": 0.5}, '
    '{"label": "1", "value": 1}, {"label": "2", "value": 2}, '
    '{"label": "More than 50 years", "value": 50}])'
)


class Coded(BaseModel):
    label: str
    value: float


class EncodeArgs(BaseModel):
    column: str
    labels: list[Coded]


def _schema(ws: Workspace) -> dict[str, Any]:
    ids = orders.open_columns(ws)
    return {
        "type": "object",
        "properties": {
            "column": {
                "type": "string",
                "description": "A column with no coding yet.",
                **({"enum": ids} if ids else {}),
            },
            "labels": {
                "type": "array",
                "description": "Every label of the column, lowest first, each with its number.",
                "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"}, "value": {"type": "number"}},
                    "required": ["label", "value"],
                },
            },
        },
        "required": ["column", "labels"],
    }


def _encode(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, EncodeArgs) else EncodeArgs.model_validate(args)
    ws = current_workspace()
    labels = [x.model_dump() for x in given.labels]
    found = violations(orders.RULES, orders.Call(ws, given.column, labels))
    if found:
        return observation(found)
    orders.record(ws, given.column, labels)
    left = orders.open_columns(ws)
    return accepted(
        stored=given.column,
        **({"next": f"{len(left)} more open: {', '.join(left)}"} if left else {}),
    )


def order_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "encode_order",
                describe(_SUMMARY, orders.RULES, [_EXAMPLE]),
                EncodeArgs,
                _encode,
                mutates=True,
            ),
            ENCODE_ORDER.name,
            schema=_schema,
        )
    ]
