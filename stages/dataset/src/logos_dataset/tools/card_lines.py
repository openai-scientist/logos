"""The tool that adds a line the researcher asked for to the data card (see
``logos_dataset.card_lines``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace, requests
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import card_lines

ADD_CARD_LINE = ActionType(name="dataset.add_card_line", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Put a limit or a note the researcher asked for on the data card. Send the id of their "
    "request, limit or note, and the part of the request that states it, copied from their "
    "words. Use it when a request asks the card to say something no tool computes (the question "
    "is causal, the data were taken once, how the zeros are read). The line is theirs: it is "
    "printed as their words. A fact a record already holds needs no line: decline the request "
    "and name the record."
)
_EXAMPLE = (
    'add_card_line(request="Q7", kind="limit", text="the data were collected once, so no '
    'change over time is seen")'
)


class AddCardLineArgs(BaseModel):
    request: str
    kind: str
    text: str


def _schema(ws: Workspace) -> dict[str, Any]:
    ids = [r["id"] for r in requests.held(ws)]
    return {
        "type": "object",
        "properties": {
            "request": {
                "type": "string",
                "description": "The id of the request that asks for the line.",
                **({"enum": ids} if ids else {}),
            },
            "kind": {"type": "string", "enum": list(card_lines.KINDS)},
            "text": {"type": "string", "description": "Copied from the words of the request."},
        },
        "required": ["request", "kind", "text"],
    }


def _add_card_line(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, AddCardLineArgs) else AddCardLineArgs.model_validate(args)
    call = card_lines.Call(current_workspace(), given.request, given.kind, given.text)
    if found := violations(card_lines.RULES, call):
        return observation(found)
    card_lines.record(call)
    return accepted(stored=given.request)


def card_line_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "add_card_line",
                describe(_SUMMARY, card_lines.RULES, [_EXAMPLE]),
                AddCardLineArgs,
                _add_card_line,
                mutates=True,
            ),
            ADD_CARD_LINE.name,
            schema=_schema,
        )
    ]
