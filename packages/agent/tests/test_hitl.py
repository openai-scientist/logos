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
        disclosure=CellDisclosure(min_cell=5),
        **kw,
    )
    holder[:] = [rt]
    return rt


def _call(name, args, call_id):
    return function_call(name, {**args, "why": "because"}, call_id=call_id)


def _texts(items) -> str:
    return json.dumps(list(items), ensure_ascii=False, default=str)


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
