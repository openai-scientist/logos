"""The tool that puts a finding of the screening into plain words (see ``logos_dataset.gaps``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import gaps

EXPLAIN_FINDING = ActionType(name="dataset.explain_finding", group=ActionGroup.object_drafting)

_SUMMARY = (
    "Say in plain words why a finding of the screening holds, for a finding that is still open: "
    "today a gap of the questionnaire, a column with no value at some levels of another. Read "
    "the labels and meanings of the columns first. The sentence is kept as a reading of the "
    "file, never as a fact, and it goes into the limits."
)
_EXAMPLE = (
    'explain_finding(finding="screen:gated_missing:JobSat:Employment", explanation="JobSat is '
    "empty when Employment is Student or Retired, probably because it asks only people with a "
    'job.")'
)


class ExplainFindingArgs(BaseModel):
    finding: str
    explanation: str


def _schema(ws: Workspace) -> dict[str, Any]:
    """The arguments: the finding is one of the ids that are open now."""
    ids = gaps.open_ids(ws)
    return {
        "type": "object",
        "properties": {
            "finding": {
                "type": "string",
                "description": "The id of an open finding.",
                **({"enum": ids} if ids else {}),
            },
            "explanation": {
                "type": "string",
                "description": "The likely reason, in everyday words.",
            },
        },
        "required": ["finding", "explanation"],
    }


def _explain_finding(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = (
        args if isinstance(args, ExplainFindingArgs) else ExplainFindingArgs.model_validate(args)
    )
    ws = current_workspace()
    found = violations(gaps.RULES, gaps.Call(ws, given.finding, given.explanation))
    if found:
        return observation(found)
    gaps.record(ws, given.finding, given.explanation)
    left = gaps.open_ids(ws)
    return accepted(
        stored=given.finding,
        **({"next": f"{len(left)} more open: {', '.join(left)}"} if left else {}),
    )


def gap_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "explain_finding",
                describe(_SUMMARY, gaps.RULES, [_EXAMPLE]),
                ExplainFindingArgs,
                _explain_finding,
                mutates=True,
            ),
            EXPLAIN_FINDING.name,
            schema=_schema,
        )
    ]
