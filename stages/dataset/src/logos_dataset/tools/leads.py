"""The tool that searches for leads from the findings (see ``logos_dataset.leads``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset import leads

INVESTIGATE = ActionType(name="dataset.investigate", group=ActionGroup.read_compute)

_SUMMARY = (
    "Search for leads for the hypotheses, starting from a finding: relate every other column with "
    "a column the finding is about, on the exploration rows of the split only. Code computes each "
    "p value and a noise bar from shuffles of the target, and keeps as a lead only a column below "
    "the bar. A lead is exploratory: it changes no verdict and no value."
)
_EXAMPLE = 'investigate(target="ConvertedCompYearly", candidates=[])'


class InvestigateArgs(BaseModel):
    target: str
    candidates: list[str] = Field(default_factory=list)


def _schema(ws: Workspace) -> dict[str, Any]:
    ids = leads.open_targets(ws)
    return {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "A column a finding is about, not searched yet.",
                **({"enum": ids} if ids else {}),
            },
            "candidates": {
                "type": "array",
                "description": "The columns to relate with the target; empty: every column a "
                "search may read.",
                "items": {"type": "string"},
            },
        },
        "required": ["target"],
    }


def _investigate(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, InvestigateArgs) else InvestigateArgs.model_validate(args)
    ws = current_workspace()
    found = violations(leads.RULES, leads.Call(ws, given.target, given.candidates))
    if found:
        return observation(found)
    result = leads.search(ctx, ws, given.target, given.candidates)
    left = leads.open_targets(ws)
    more = (
        {"next": f"{len(left)} more open: {', '.join(left)}"}
        if left and not leads.spent(ws)
        else {}
    )
    return accepted(**result, **more)


def lead_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "investigate",
                describe(_SUMMARY, leads.RULES, [_EXAMPLE]),
                InvestigateArgs,
                _investigate,
                mutates=True,
            ),
            INVESTIGATE.name,
            schema=_schema,
        )
    ]
