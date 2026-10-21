"""The structured call: one ``submit`` tool whose argument is a JSON object."""

import json
from typing import Any

import pytest

from logos_engine.agent import Reply, ToolCall
from logos_engine.provider import ProviderUnavailable
from logos_engine.spec import SpecError
from logos_engine.structured import (
    SUBMIT,
    BadReply,
    CallFailed,
    ask,
    obj,
    repair_messages,
    strings,
    submit_tool,
)

SCHEMA = obj({"a": {"type": "string"}, "tags": strings("t")}, ["a"])


class _Client:
    def __init__(self, reply: Reply | None = None, exc: Exception | None = None) -> None:
        self.reply = reply
        self.exc = exc
        self.calls: list[tuple[list[dict], list[dict]]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        self.calls.append((messages, tools))
        if self.exc is not None:
            raise self.exc
        assert self.reply is not None
        return self.reply


def _reply(*args: str | dict[str, Any]) -> Reply:
    return Reply(tool_calls=tuple(ToolCall(f"c{i}", SUBMIT, a) for i, a in enumerate(args)))


def test_ask_returns_the_object_and_its_text():
    raw = '{"a": "x", "tags": ["p"]}'
    client = _Client(_reply(raw))
    data, text = ask(client, [{"role": "user", "content": "q"}], SCHEMA)
    assert data == {"a": "x", "tags": ["p"]}
    assert text == raw
    tools = client.calls[0][1]
    assert tools[0]["function"]["name"] == SUBMIT
    assert tools[0]["function"]["parameters"] == SCHEMA
    # arguments already parsed: the text is their JSON
    data, text = ask(_Client(_reply({"a": "y"})), [], SCHEMA)
    assert data == {"a": "y"} and json.loads(text) == {"a": "y"}


def test_two_submit_calls_are_a_bad_reply():
    with pytest.raises(BadReply):
        ask(_Client(_reply('{"a": "x"}', '{"a": "y"}')), [], SCHEMA)
    with pytest.raises(BadReply):
        ask(_Client(Reply()), [], SCHEMA)


def test_nan_is_a_bad_reply():
    with pytest.raises(BadReply, match="NaN"):
        ask(_Client(_reply('{"a": NaN}')), [], SCHEMA)
    with pytest.raises(BadReply):
        ask(_Client(_reply("{not json")), [], SCHEMA)


def test_non_object_is_a_bad_reply():
    with pytest.raises(BadReply, match="object"):
        ask(_Client(_reply("[1, 2]")), [], SCHEMA)


def test_schema_without_properties_is_a_spec_error():
    with pytest.raises(SpecError):
        submit_tool({"type": "object"})
    with pytest.raises(SpecError):
        submit_tool({"type": "object", "properties": {}})
    with pytest.raises(SpecError):
        ask(_Client(_reply("{}")), [], {"type": "object"})


def test_provider_unavailable_propagates():
    exc = ProviderUnavailable("down")
    with pytest.raises(ProviderUnavailable) as info:
        ask(_Client(exc=exc), [], SCHEMA)
    assert info.value is exc


def test_other_client_errors_become_call_failed():
    boom = RuntimeError("boom")
    with pytest.raises(CallFailed, match="boom") as info:
        ask(_Client(exc=boom), [], SCHEMA)
    assert info.value.__cause__ is boom


def test_repair_messages_append_answer_and_errors():
    base = [{"role": "user", "content": "q"}]
    out = repair_messages(base, '{"a": 1}', "fix a")
    assert out == [
        *base,
        {"role": "assistant", "content": '{"a": 1}'},
        {"role": "user", "content": "fix a"},
    ]
    assert len(base) == 1
    assert repair_messages(base, None, "fix")[1]["content"] == ""
