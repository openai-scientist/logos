"""A failed tool call names its cause in the agent.tool event, as code reads it; the message of an
unexpected exception stays out of the event, since it can quote a cell of the table."""

import json

import httpx
from agent_support import USAGE, Host, Q, ScriptLLM, accept, go, searcher, step

from logos_engine import Reply, Tool
from logos_engine.agent import ToolCall
from logos_engine.host import MemoryLogStore

CELL = "patient-4471-secret-cell"


def _failed_events(host: Host) -> list[dict]:
    return [p for t, p in host.events if t.endswith("agent.tool") and not p["ok"]]


async def _run(script, tools) -> tuple[Host, MemoryLogStore]:
    logs = MemoryLogStore()
    host = Host(ScriptLLM(script), logs)
    await go(host, tools=tools)
    return host, logs


def _raises(exc: Exception) -> Tool:
    def run(ctx, args: Q):
        raise exc

    return Tool("boom", "fails", Q, run)


async def test_an_unexpected_exception_is_named_by_class_and_its_message_stays_in_the_agent_log():
    host, logs = await _run(
        [step(("boom", {"q": "x"})), accept()], [_raises(ValueError(f"cannot parse {CELL}"))]
    )
    (event,) = _failed_events(host)
    assert event["cause"] == "tool_exception" and event["error"] == "ValueError"
    assert CELL not in json.dumps(host.events)
    # positive control: the full message is in the agent log, so the matcher can find it there
    assert CELL in json.dumps(logs.read("a"))


async def test_the_service_log_names_where_an_unexpected_exception_was_raised(caplog):
    with caplog.at_level("ERROR", logger="logos_engine.agent"):
        await _run(
            [step(("boom", {"q": "x"})), accept()], [_raises(ValueError(f"cannot parse {CELL}"))]
        )
    (line,) = [r.getMessage() for r in caplog.records if "raised" in r.getMessage()]
    assert "tool boom raised ValueError at " in line and " run" in line
    assert "test_tool_failure_cause.py:" in line, "the frame that raised is named"
    assert CELL not in line, "the message of the exception is not in the service log"


async def test_an_outside_service_that_fails_is_external_source():
    host, _ = await _run(
        [step(("boom", {"q": "x"})), accept()], [_raises(httpx.ConnectError("source down"))]
    )
    (event,) = _failed_events(host)
    assert event["cause"] == "external_source" and "source down" in event["error"]


async def test_arguments_the_tool_schema_refuses_are_invalid_arguments():
    host, _ = await _run([step(("search", {"wrong": 1})), accept()], [searcher()])
    (event,) = _failed_events(host)
    assert event["cause"] == "invalid_arguments" and "q" in event["error"]


async def test_arguments_that_do_not_parse_are_invalid_arguments():
    bad = Reply(tool_calls=(ToolCall(id="c0", name="search", arguments="{"),), usage=USAGE)
    host, _ = await _run([bad, accept()], [searcher()])
    (event,) = _failed_events(host)
    assert event["cause"] == "invalid_arguments"


async def test_a_reply_cut_at_the_length_limit_is_reply_cut():
    bad = Reply(
        tool_calls=(ToolCall(id="c0", name="search", arguments="{"),),
        usage=USAGE,
        finish_reason="length",
    )
    host, _ = await _run([bad, accept()], [searcher()])
    (event,) = _failed_events(host)
    assert event["cause"] == "reply_cut"


async def test_a_name_no_tool_has_is_unknown_tool():
    host, _ = await _run([step(("nope", {"q": "x"})), accept()], [searcher()])
    (event,) = _failed_events(host)
    assert event["cause"] == "unknown_tool" and "nope" in event["error"]


async def test_an_error_the_tool_answers_is_refused_with_its_words():
    def run(ctx, args: Q):
        return {"error": "the column is not in the table"}

    host, _ = await _run([step(("no", {"q": "x"})), accept()], [Tool("no", "refuses", Q, run)])
    (event,) = _failed_events(host)
    assert event["cause"] == "refused" and event["error"] == "the column is not in the table"


async def test_a_call_that_succeeds_has_no_cause():
    host, _ = await _run([step(("search", {"q": "x"})), accept()], [searcher()])
    assert _failed_events(host) == []
    assert all("cause" not in p for t, p in host.events if t.endswith("agent.tool"))


async def test_every_tool_event_and_turn_event_carries_its_milliseconds():
    host, _ = await _run([step(("search", {"q": "x"})), accept()], [searcher()])
    tools = [p for t, p in host.events if t.endswith("agent.tool")]
    turns = [p for t, p in host.events if t.endswith("agent.turn")]
    assert tools and all(isinstance(p["ms"], int) and p["ms"] >= 0 for p in tools)
    assert turns and all(p["model_ms"] >= 0 and p["tools_ms"] >= 0 for p in turns)
