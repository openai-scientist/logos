"""The tool that proposes groups for the labels of a column (see ``logos_dataset.label_groups``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import label_groups

GROUP_LABELS = ActionType(name="dataset.group_labels", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Propose groups for the many labels of a column of the question, by meaning: tools into "
    "families of tools, countries into regions. Every label goes into one group. The table is "
    "kept as a proposal on the data card; no column is made and the data do not change."
)
_EXAMPLE = (
    'group_labels(column="Country", groups=[{"name": "Europe", "labels": ["France", "Spain"]}, '
    '{"name": "Asia", "labels": ["Japan", "India"]}])'
)


class Group(BaseModel):
    name: str
    labels: list[str]


class GroupLabelsArgs(BaseModel):
    column: str
    groups: list[Group]


def _schema(ws: Workspace) -> dict[str, Any]:
    ids = label_groups.open_columns(ws)
    return {
        "type": "object",
        "properties": {
            "column": {
                "type": "string",
                "description": "A column with no proposal yet.",
                **({"enum": ids} if ids else {}),
            },
            "groups": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "labels": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "labels"],
                },
            },
        },
        "required": ["column", "groups"],
    }


def _group_labels(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, GroupLabelsArgs) else GroupLabelsArgs.model_validate(args)
    ws = current_workspace()
    groups = [g.model_dump() for g in given.groups]
    call = label_groups.Call(ctx, ws, given.column, groups)
    found = violations(label_groups.RULES, call)
    if found:
        return observation(found)
    label_groups.record(ws, given.column, groups, call.counted)
    left = label_groups.open_columns(ws)
    return accepted(
        stored=given.column,
        **({"next": f"{len(left)} more open: {', '.join(left)}"} if left else {}),
    )


def label_group_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "group_labels",
                describe(_SUMMARY, label_groups.RULES, [_EXAMPLE]),
                GroupLabelsArgs,
                _group_labels,
                mutates=True,
            ),
            GROUP_LABELS.name,
            schema=_schema,
        )
    ]
