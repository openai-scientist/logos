"""A failed tool call names its cause in the agent.tool event, as code reads it; the message of an
unexpected exception stays out of the event, since it can quote a cell of the table."""

import json

from agent_support import Host, Q, ScriptLLM, accept, go, step

from logos_engine import Tool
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
    assert event["where"].endswith(" run")  # the code path, innermost last, with no message
    assert CELL not in json.dumps(host.events)
    # positive control: the full message is in the agent log, so the matcher can find it there
    assert CELL in json.dumps(logs.read("a"))
