"""The events of a turn: what the researcher sees, in the order it happens.

Every event is a plain dict with ``v`` (the format), ``type``, ``summary`` (one
sentence the frontend shows as it is), ``turn_id``, ``role`` and ``model``. Every event but
``message.delta`` is written to the record before it is sent, so the record rebuilds the sequence.
An event holds only what the model was shown (after ``Disclosure``) or what it wrote, never a raw
tool result and never a key.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

VERSION = 1

AgentEvent = dict[str, Any]


class Role(StrEnum):
    """Who the agent is in this session; the critic runs on another model."""

    GUIDE = "guide"
    DEMO = "demo"
    TUTOR = "tutor"
    ASSISTANT = "assistant"
    CRITIC = "critic"


class Change(StrEnum):
    """How deep a data change goes: the mode decides which tiers wait for the researcher."""

    FORMAT = "format"
    VALUE = "value"
    ROWS = "rows"  # drops or merges rows
    OUTCOME = "outcome"


TURN_STARTED = "turn.started"
TURN_FINISHED = "turn.finished"
MESSAGE_DELTA = "message.delta"
MESSAGE_DONE = "message.done"
TOOL_STARTED = "tool.started"
TOOL_FINISHED = "tool.finished"
LOOK_RECORDED = "rule.look_recorded"
WITHHELD = "rule.withheld"
APPROVAL_REQUESTED = "approval.requested"
APPROVAL_DECIDED = "approval.decided"
FAST_APPROVAL = "nudge.fast_approval"
USAGE = "usage"
CRITIC_UNAVAILABLE = "rule.critic_unavailable"
REASONING = "agent.reasoning"
PLAN_UPDATED = "plan.updated"
USER_MESSAGE_DELIVERED = "user.message.delivered"

#: the argument every tool takes besides its own: why the agent makes this call
WHY = "why"
WHY_DESCRIPTION = (
    "At most 12 words, in English whatever language the researcher writes: why you make this "
    "call now."
)
#: the same for a call the researcher must approve: it is what they read before they decide
DECISION_WHY_DESCRIPTION = (
    "What the researcher reads before approving, in English: two or three short sentences on what "
    "approving changes for their question, what you recommend and why, and what is lost if they "
    "say no. A call that runs without asking needs one short sentence. Ask only for what you "
    "recommend: what you would have them check first, check yourself before you ask, and say what "
    "you found."
)

FINISHED = {
    "done": "The turn is done.",
    "waiting_approval": "The turn stopped to wait for your approval.",
    "failed": "The turn failed and stopped.",
    "cancelled": "The turn was cancelled; nothing of it runs on.",
    "incomplete": "The turn reached the safety net of model calls; send 'continue' to go on.",
    "paused": "The turn is paused: its budget is spent; raise it or send 'continue'.",
    "interrupted": "The turn was interrupted before it ended; send 'continue' to go on.",
}
LOOK_TEXT = "Sealed; this look of the agent at the outcome is written in the look log."
WITHHELD_TEXT = (
    "The result holds raw rows, so it was not sent to the agent: rows do not leave the sandbox."
)
DELTA_TEXT = "The agent is writing its answer."
NOT_INDEPENDENT = "not independently critiqued"
DELIVERED_TEXT = "The agent received the message you sent while it ran."
RESPONSE_NAMES = {
    "choose": "chose",
    "answer": "answered",
    "clarify": "asked back",
    "defer": "put it off",
}


def response_text(response: str, text: str | None) -> str:
    name = RESPONSE_NAMES.get(response, response)
    return f"You {name}: {text}." if text else f"You {name}."


def provider_text(provider: dict[str, Any], resume_at: str | None = None) -> str:
    code = provider.get("status_code") or "no connection"
    if code == 429:
        on = resume_at or ""
        return (
            "The AI service reached its usage limit, so I had to stop. Nothing is lost: what was "
            "done so far is kept. "
            + (f"I go on by myself on {on[:10]} at {on[11:16]} UTC, or when you write." if on
               else "Send 'continue' once the limit is lifted and I go on from there.")
        )  # fmt: skip
    return (
        "The AI service is not answering right now, so I had to stop. Nothing is lost: what was "
        "done so far is kept. Send 'continue' in a few minutes and I go on from there. "
        f"(Model provider: {code}, {provider.get('attempts') or '?'} attempts.)"
    )


def plan_text(done: int, total: int) -> str:
    return f"Plan: {done} of {total} steps done."


def with_why(schema: dict[str, Any], *, decision: bool = False) -> dict[str, Any]:
    """A tool's parameter schema with ``why`` added as a required string. ``decision``: the
    researcher approves the call, so its ``why`` is written for them."""
    about = DECISION_WHY_DESCRIPTION if decision else WHY_DESCRIPTION
    why = {"type": "string", "description": about}
    schema = _untitled(schema)
    properties = {**(schema.get("properties") or {}), WHY: why}
    required = [*(r for r in schema.get("required") or [] if r != WHY), WHY]
    return {**schema, "properties": properties, "required": required}


def _untitled(schema: Any) -> Any:
    """The schema without the titles pydantic makes of the names: the model reads each name once."""
    if isinstance(schema, list):
        return [_untitled(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {
        key: {name: _untitled(item) for name, item in value.items()}
        if key in ("properties", "$defs")
        else value
        if key in ("default", "enum", "const", "examples")
        else _untitled(value)
        for key, value in schema.items()
        if key != "title"
    }


def split_why(arguments: Any) -> tuple[Any, str | None]:
    """The call's arguments without ``why``, and its ``why`` (None when the call gave none)."""
    if not isinstance(arguments, dict) or WHY not in arguments:
        return arguments, None
    rest = {k: v for k, v in arguments.items() if k != WHY}
    why = arguments[WHY]
    return rest, why if isinstance(why, str) else None


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return "?"


def title_of(template: str | None, name: str, arguments: Any) -> str:
    """The tool's title with the call's arguments filled in, e.g. "Run the checks on d1"."""
    if not template:
        return f"tool {name}"
    values = _Blank(arguments) if isinstance(arguments, dict) else _Blank()
    try:
        return template.format_map(values)
    except (ValueError, IndexError, AttributeError):
        return template


def tool_finished_text(title: str, status: str, duration_ms: int, discarded: bool) -> str:
    text = {
        "ran": f"Done: {title} ({duration_ms} ms).",
        "refused": f"Refused: {title}.",
        "withheld": f"Ran {title} but held its result back.",
        "failed": f"Failed: {title}.",
    }[status]
    if discarded:
        text += " The result was dropped: the turn was cancelled."
    return text


def usage_text(calls: int, input_tokens: int, output_tokens: int) -> str:
    return f"{calls} model calls: {input_tokens} tokens in, {output_tokens} tokens out."


def fast_approval_text(seconds: float) -> str:
    return (
        f"You approved after {seconds:.1f} seconds. Read the preview of the effect "
        "before you approve a change."
    )
