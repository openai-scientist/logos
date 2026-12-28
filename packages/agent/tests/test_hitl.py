"""The researcher works with the agent: the plan it shows (``plan.updated``, a step done when its
tool runs), the conversation it remembers (the SDK's Session), a message sent while a turn runs
(it reaches the model before its next call). Scripted model."""

from __future__ import annotations

import json

import httpx
import openai
from agents import SQLiteSession
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    PLAN,
    PROVIDER_UNAVAILABLE,
    CellDisclosure,
    Change,
    MemoryRecord,
    Result,
    Runtime,
    tool,
)

holder: list[Runtime] = []


@tool(reads_outcome=False, changes_data=False, decision=False, title="Count {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    return Result({"count": {"n": 50}})


@tool(reads_outcome=False, changes_data=Change.FORMAT, decision=False, words=["changed"],
      title="Change the type of {column}")  # fmt: skip
def retype(column: str) -> Result:
    """Change the storage type of a column."""
    return Result({"changed": {"n": 1}})


@tool(
    reads_outcome=False, changes_data=False, decision=False, words=["done"], title="Interrupt"
)
def interrupt(note: str) -> Result:
    """A tool during which the researcher acts: sends a message."""
    holder[0].send("Also check column income please")
    return Result({"done": {"n": 1}})


@tool(reads_outcome=False, changes_data=Change.VALUE, decision=True, words=["changed"],
      title="Drop {column}")  # fmt: skip
def drop(column: str) -> Result:
    """Drop a column (the researcher approves)."""
    return Result({"changed": {"n": 1}})


def make(model, record, **kw) -> Runtime:
    rt = Runtime(
        model=model,
        tools=[count_rows, retype, interrupt, drop],
        instructions="You are a research assistant.",
        record=record,
        disclosure=CellDisclosure(),
        **kw,
    )
    holder[:] = [rt]
    return rt


def _call(name, args, call_id):
    return function_call(name, {**args, "why": "because"}, call_id=call_id)


def _texts(items) -> str:
    return json.dumps(list(items), ensure_ascii=False, default=str)


async def test_the_plan_is_shown_and_a_step_is_done_when_its_tool_runs():
    steps = [
        {"task": "count group a", "why": "size it", "needs_decision": False, "tool": "count_rows"},
        {"task": "fix types", "why": "clean", "needs_decision": True, "tool": "retype"},
    ]
    model = ScriptedModel(
        [
            [_call(PLAN, {"steps": steps}, "p")],
            [_call("count_rows", {"group": "a"}, "c")],
            [assistant_message("counted")],
        ]
    )
    record = MemoryRecord()
    rt = make(model, record)
    assert PLAN in [t.name for t in rt.agent.tools]
    await rt.run("go")
    shown, done = record.of_type("plan.updated")
    assert [s["state"] for s in shown["steps"]] == ["pending", "pending"]
    assert shown["steps"][1]["needs_decision"] is True
    assert [s["state"] for s in done["steps"]] == ["done", "pending"]
    assert rt.plan[0]["state"] == "done"
    # showing the plan is no run of code: it never shows as a (failed) sandbox command
    assert not [e for e in record.entries if e.get("tool") == PLAN]


async def test_the_second_turn_gets_the_first_through_the_session():
    session = SQLiteSession("conversation-1")
    model = ScriptedModel(
        [
            [_call("count_rows", {"group": "a"}, "c")],
            [assistant_message("Group a has 50 rows.")],
            [assistant_message("As I said, 50.")],
        ]
    )
    await make(model, MemoryRecord(), session=session).run("How big is group a?")
    await make(model, MemoryRecord(), session=session).run("Remind me?")
    second = _texts(model.last_call.input)
    assert "How big is group a?" in second and "Group a has 50 rows." in second
    assert "Remind me?" in second


async def test_a_message_sent_during_the_turn_reaches_the_next_model_call():
    model = ScriptedModel(
        [
            [_call("interrupt", {"note": "message"}, "i")],
            [assistant_message("I will check income too")],
        ]
    )
    record = MemoryRecord()
    await make(model, record).run("go")
    first, second = model.calls
    assert "Also check column income please" not in _texts(first.input)
    assert "Also check column income please" in _texts(second.input)
    (delivered,) = record.of_type("user.message.delivered")
    assert delivered["text"] == "Also check column income please"
    kinds = [e["type"] for e in record.entries]
    assert kinds.index("tool.finished") < kinds.index("user.message.delivered")


async def test_a_message_is_kept_in_the_turn_across_an_approval_and_in_the_next_one():
    """It was in one model call only: the next call, the resumed turn and the next turn forgot."""
    words = "Also check column income please"
    session = SQLiteSession("conversation-2")
    model = ScriptedModel(
        [
            [_call("interrupt", {"note": "m"}, "i"), _call("count_rows", {"group": "a"}, "c")],
            [_call("drop", {"column": "x"}, "r")],
            [_call("count_rows", {"group": "b"}, "c2")],
            [assistant_message("done")],
            [assistant_message("next")],
        ]
    )
    first = await make(model, MemoryRecord(), session=session).run("go")
    assert first.status == "waiting_approval"
    saved = json.loads(json.dumps(first.state))  # another process takes it up
    rt = make(model, MemoryRecord(), session=session)
    assert (await rt.resume(saved, approve=["r"])).status == "done"
    await make(model, MemoryRecord(), session=session).run("and now?")
    assert [_texts(c.input).count(words) for c in model.calls] == [0, 1, 1, 1, 1]
    for call in model.calls:
        open_calls = set()
        for item in call.input:
            if item.get("type") == "function_call":
                open_calls.add(item["call_id"])
            elif item.get("type") == "function_call_output":
                open_calls.remove(item["call_id"])
            elif item.get("role") == "user":
                assert not open_calls  # never between a call and its result


async def test_a_message_sent_while_the_last_answer_is_written_is_answered():
    class Late(ScriptedModel):
        async def stream_response(self, *args, **kwargs):
            if len(self.calls) == 0:
                assert holder[0].send("one more thing")
            async for event in super().stream_response(*args, **kwargs):
                yield event

    model = Late([[assistant_message("done")], [assistant_message("that too")]])
    record = MemoryRecord()
    rt = make(model, record, session=SQLiteSession("conversation-3"))
    outcome = await rt.run("go")
    assert outcome.status == "done" and _texts(model.last_call.input).count("one more thing") == 1
    assert len(record.of_type("user.message.delivered")) == 1
    assert rt.send("too late") is False  # the caller starts a new turn with it


class DownModel(ScriptedModel):
    """A provider that answers 503 on every call, after the client's own retries."""

    def __init__(self) -> None:
        super().__init__([])
        self._client = type("Client", (), {"max_retries": 5})()

    def _down(self):
        request = httpx.Request("POST", "http://router.test/v1/chat/completions")
        return openai.InternalServerError(
            "Service Unavailable", response=httpx.Response(503, request=request), body=None
        )

    async def get_response(self, *args, **kwargs):
        raise self._down()

    async def stream_response(self, *args, **kwargs):
        raise self._down()
        yield  # pragma: no cover - an async generator that never yields


async def test_a_provider_down_after_its_retries_interrupts_the_turn_and_it_goes_on_after():
    record = MemoryRecord()
    rt = make(DownModel(), record)
    outcome = await rt.run("go")  # no exception
    assert outcome.status == "interrupted" and outcome.output is None
    (finished,) = record.of_type("turn.finished")
    assert finished["status"] == "interrupted" and finished["reason"] == PROVIDER_UNAVAILABLE
    assert finished["provider"]["status_code"] == 503
    assert finished["provider"]["attempts"] == 6
    assert finished["provider"]["elapsed_ms"] >= 0
    # the same runtime takes the next turn once the provider answers again
    rt.agent.model = ScriptedModel([[assistant_message("back")]])
    again = await rt.run("continue")
    assert again.status == "done" and again.output == "back"


class BrokenStreamModel(DownModel):
    """A provider that breaks the stream off with an error event: the SDK raises the bare
    ``APIError``, with no HTTP status."""

    def _down(self):
        request = httpx.Request("POST", "http://router.test/v1/responses")
        return openai.APIError("upstream stream error", request=request, body=None)


async def test_a_stream_the_provider_breaks_off_interrupts_the_turn_and_does_not_fail_it():
    record = MemoryRecord()
    outcome = await make(BrokenStreamModel(), record).run("go")
    assert outcome.status == "interrupted"
    (finished,) = record.of_type("turn.finished")
    assert finished["reason"] == PROVIDER_UNAVAILABLE
    assert finished["provider"]["status_code"] is None
    assert finished["provider"]["error"] == "APIError"
