"""The tool that notes what the documentation says of how the data came to be (see
``logos_dataset.method_notes``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import method_notes

QUOTE_METHOD = ActionType(name="dataset.quote_method", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Note what the documentation of the source says about one topic: how the people were "
    "recruited, when the data were collected, or how a column of the question is measured. Read "
    "the documents with read_document first. Send one sentence and the exact passage that backs "
    "it, or mark the topic silent when the documents say nothing. The note goes on the data card "
    "as a reading of the documents; it removes no limit."
)
_EXAMPLE = (
    'quote_method(topic="recruitment", statement="People joined by answering an open link on a '
    'developer site.", quote="The survey link was posted on the site and anyone could answer.")'
)


class QuoteMethodArgs(BaseModel):
    topic: str
    statement: str = ""
    quote: str = ""
    silent: bool = False


def _schema(ws: Workspace) -> dict[str, Any]:
    """The arguments: the topic is one of those with no note yet."""
    ids = method_notes.open_topics(ws)
    return {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "A topic with no note yet.",
                **({"enum": ids} if ids else {}),
            },
            "statement": {"type": "string", "description": "One sentence, from the passage."},
            "quote": {"type": "string", "description": "The exact passage, from one page."},
            "silent": {
                "type": "boolean",
                "description": "True when the documents say nothing on the topic.",
            },
        },
        "required": ["topic"],
    }


def _quote_method(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, QuoteMethodArgs) else QuoteMethodArgs.model_validate(args)
    ws = current_workspace()
    call = method_notes.Call(
        ws,
        given.topic,
        given.statement,
        given.quote,
        given.silent,
        ctx.settings.quote_min_chars,
    )
    found = violations(method_notes.RULES, call)
    if found:
        return observation(found)
    method_notes.record(ws, given.topic, given.statement, given.quote, given.silent)
    left = method_notes.open_topics(ws)
    return accepted(
        stored=given.topic,
        **({"next": f"{len(left)} more open: {', '.join(left)}"} if left else {}),
    )


def method_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "quote_method",
                describe(_SUMMARY, method_notes.RULES, [_EXAMPLE]),
                QuoteMethodArgs,
                _quote_method,
                mutates=True,
            ),
            QUOTE_METHOD.name,
            schema=_schema,
        )
    ]
