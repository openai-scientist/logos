"""One structured model call: the model answers through a ``submit`` tool whose argument is a
JSON object. The client retries provider errors itself (``llm.py``)."""

import json
from typing import Any

from logos_engine.budget import BudgetExhausted, StageCapReached, TokenBudget
from logos_engine.provider import ProviderUnavailable
from logos_engine.spec import SpecError

SUBMIT = "submit"


def submit_tool(schema: dict[str, Any]) -> dict[str, Any]:
    # A schema with no properties lets some providers send {}: every call declares its keys.
    if not schema.get("properties"):
        raise SpecError("the submit tool schema needs a non-empty 'properties'")
    return {
        "type": "function",
        "function": {
            "name": SUBMIT,
            "description": "Submit the answer as a JSON object",
            "parameters": schema,
        },
    }


def strings(description: str = "") -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": description}


def obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


class CallFailed(Exception):
    """The call failed after the client's retries (not a provider outage)."""


class BadReply(Exception):
    """The model answered, but not with one JSON object in the submit tool."""


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def ask(
    client: Any,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    budget: TokenBudget | None = None,
) -> tuple[dict[str, Any], str]:
    """Return the object and its text. Raises ``CallFailed``, ``BadReply`` or ``SpecError``;
    ``ProviderUnavailable`` and the stage budget errors propagate so the runner can pause the
    run or end the stage. An exhausted ``budget`` (the caller's task budget) fails the call
    before it is sent."""
    tool = submit_tool(schema)
    if budget is not None and budget.exhausted:
        raise CallFailed(f"the {budget.name} token budget is used up")
    try:
        reply = client.complete(messages, [tool])
    except (ProviderUnavailable, BudgetExhausted, StageCapReached):
        raise
    except Exception as exc:  # any other failure; the step records a gap or fails
        raise CallFailed(str(exc)) from exc
    calls = [c for c in reply.tool_calls if c.name == SUBMIT]
    if len(calls) != 1:
        raise BadReply("exactly one submit tool call is required")
    raw = calls[0].arguments
    try:
        data = json.loads(raw, parse_constant=_no_constant) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise BadReply(f"the answer is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BadReply("the answer must be a JSON object")
    return data, raw if isinstance(raw, str) else json.dumps(raw)


def repair_messages(
    messages: list[dict[str, Any]], raw: str | None, repair: str
) -> list[dict[str, Any]]:
    """The conversation plus the model's own answer and the errors, for one repair call."""
    return [
        *messages,
        {"role": "assistant", "content": raw or ""},
        {"role": "user", "content": repair},
    ]
