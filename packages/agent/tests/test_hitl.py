"""The researcher works with the agent: the plan it shows (``plan.updated``, a step done when its
tool runs), the conversation it remembers (the SDK's Session), a message sent while a turn runs
(it reaches the model before its next call) and a mode changed during a turn (the next tool call
follows it). Scripted model."""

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
    MemorySeal,
    Mode,
    Result,
    Runtime,
    tool,
)

holder: list[Runtime] = []


@tool(reads_outcome=False, changes_data=False, decision=False, title="Đếm {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    return Result({"count": {"n": 50}})


@tool(reads_outcome=False, changes_data=Change.FORMAT, decision=False, words=["changed"],
      title="Đổi kiểu {column}")  # fmt: skip
def retype(column: str) -> Result:
    """Change the storage type of a column."""
    return Result({"changed": {"n": 1}})


@tool(
    reads_outcome=False, changes_data=False, decision=False, words=["done"], title="Nhắn giữa lượt"
)
def interrupt(note: str) -> Result:
    """A tool during which the researcher acts: sends a message, or changes the mode."""
    if note == "message":
        holder[0].send("Also check column income please")
    else:
        holder[0].set_mode(Mode.GUIDED)
    return Result({"done": {"n": 1}})


def make(model, record, **kw) -> Runtime:
    rt = Runtime(
        model=model,
        tools=[count_rows, retype, interrupt],
        instructions="You are a research assistant.",
        record=record,
        seal=MemorySeal(True),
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
    rt = make(model, record, mode=Mode.TOGETHER)
    assert PLAN in [t.name for t in rt.agent.tools]
    await rt.run("go")
    shown, done = record.of_type("plan.updated")
    assert [s["state"] for s in shown["steps"]] == ["pending", "pending"]
    assert shown["steps"][1]["needs_decision"] is True
    assert [s["state"] for s in done["steps"]] == ["done", "pending"]
    assert rt.plan[0]["state"] == "done"


async def test_guided_mode_makes_the_phase_list_the_plan_and_set_plan_optional():
    # the spec phase-guide-1 (decision 9): the list of work of the phase replaces "call
    # set_plan before any other tool"
    model = ScriptedModel([[assistant_message("ok")]])
    await make(model, MemoryRecord(), mode=Mode.GUIDED).run("go")
    told = str(model.last_call.system_instructions)
    assert "list of work of the current phase is your plan" in told
    assert "set_plan before" not in told and "Call set_plan only" in told
    together = ScriptedModel([[assistant_message("ok")]])
    await make(together, MemoryRecord(), mode=Mode.TOGETHER).run("go")
    assert "list of work" not in str(together.last_call.system_instructions)


async def test_set_plan_shows_on_the_stream_by_its_own_name_and_ran():
    steps = [{"task": "count", "why": "size", "needs_decision": False, "tool": "count_rows"}]
    model = ScriptedModel(
        [[_call(PLAN, {"steps": steps}, "p")], [_call(PLAN, {"steps": []}, "q")],
         [assistant_message("planned")]]
    )  # fmt: skip
    record = MemoryRecord()
    await make(model, record, mode=Mode.TOGETHER).run("go")
    started = {e["call_id"]: e for e in record.of_type("tool.started")}
    finished = {e["call_id"]: e for e in record.of_type("tool.finished")}
    assert started["p"]["title"] == "Lập kế hoạch" and started["p"]["tool"] == PLAN
    assert finished["p"]["status"] == "ran" and "Lập kế hoạch" in finished["p"]["summary"]
    assert "sandbox" not in finished["p"]["summary"]
    assert finished["q"]["status"] == "refused"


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


async def test_a_mode_changed_during_the_turn_holds_from_the_next_tool_call():
    model = ScriptedModel(
        [
            [_call("retype", {"column": "age"}, "r1")],
            [_call("interrupt", {"note": "mode"}, "i")],
            [_call("retype", {"column": "income"}, "r2")],
            [assistant_message("done")],
        ]
    )
    record = MemoryRecord()
    outcome = await make(model, record, mode=Mode.TOGETHER).run("go")
    ran = [e["call_id"] for e in record.of_type("tool.finished") if e["status"] == "ran"]
    assert ran == ["r1", "i"]  # a format change ran at once in together mode, then waited
    assert outcome.status == "waiting_approval"
    assert [p.call_id for p in outcome.pending] == ["r2"]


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


def test_an_option_filled_in_with_own_words_is_no_answer_without_them():
    from logos_agent.runtime import response_of

    asked = {
        "options": [
            {"label": "No idea", "consequence": "c", "recommended": True},
            {"label": "I will state it", "consequence": "c", "recommended": False,
             "own_words": True},
        ]
    }  # fmt: skip
    assert response_of(asked, "I will state it") is None
    assert response_of(asked, {"response": "choose", "text": "I will state it"}) is None
    assert response_of(asked, "No idea") == {"response": "choose", "text": "No idea"}
    words = response_of(asked, {"response": "answer", "text": "b rises with a"})
    assert words == {"response": "answer", "text": "b rises with a"}
