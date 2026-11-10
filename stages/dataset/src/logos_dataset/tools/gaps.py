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
from logos_dataset.workspace import dictionary_of, outcome_column

EXPLAIN_FINDING = ActionType(name="dataset.explain_finding", group=ActionGroup.object_drafting)

_SUMMARY = (
    "Say in plain words why a finding of the screening holds, for a finding that is still open: "
    "today a gap of the questionnaire, a column with no value at some levels of another. Read "
    "the labels and meanings of the columns first. The sentence is kept as a reading of the "
    "file, never as a fact, and it goes into the limits. Add a test to try the reading on the "
    "table: code checks that the first column is empty in every row that holds the levels you "
    "name of another column; a reading that passes is marked as tested, never as confirmed."
)
_EXAMPLE = (
    'explain_finding(finding="screen:gated_missing:JobSat:Employment", explanation="JobSat is '
    "empty when Employment is Student or Retired, probably because it asks only people with a "
    'job.")'
)


class GapTest(BaseModel):
    column: str
    levels: list[str]


class ExplainFindingArgs(BaseModel):
    finding: str
    explanation: str
    test: GapTest | None = None


def _schema(ws: Workspace) -> dict[str, Any]:
    """The arguments: the finding is one of the ids that are open now."""
    ids = gaps.open_ids(ws)
    outcome = outcome_column(ws)
    others = [r["column"] for r in dictionary_of(ws) if r["column"] != outcome]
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
            "test": {
                "type": "object",
                "description": "Optional. Code checks that the first column of the gap is empty "
                "in every row that holds these levels of another column.",
                "properties": {
                    "column": {"type": "string", **({"enum": others} if others else {})},
                    "levels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["column", "levels"],
            },
        },
        "required": ["finding", "explanation"],
    }


def _explain_finding(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = (
        args if isinstance(args, ExplainFindingArgs) else ExplainFindingArgs.model_validate(args)
    )
    ws = current_workspace()
    test = None if given.test is None else given.test.model_dump()
    call = gaps.Call(ws, given.finding, given.explanation, test, ctx)
    found = violations(gaps.RULES, call)
    if found:
        return observation(found)
    tested = None if test is None else {**test, **(call.result or {})}
    gaps.record(ws, given.finding, given.explanation, tested)
    left = gaps.open_ids(ws)
    return accepted(
        stored=given.finding,
        **({"tested": "supported", **(call.result or {})} if test else {}),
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
