"""A plain structured call is ``run_agent`` with no tools: it is checked, repaired, logged and
replayed like an agent."""

import asyncio
import threading
from contextlib import suppress

import pytest
from agent_support import USAGE, Host, Out, ScriptLLM, accept
from pydantic import BaseModel

from logos_engine import (
    BudgetExhausted,
    Finish,
    MemoryLogStore,
    ProviderRejected,
    Reply,
    SpecError,
    StageCapReached,
    StandaloneHost,
    ToolCall,
    UsageMeter,
    json_object,
    run_call,
    run_call_blocking,
)
from logos_engine.budget import TokenBudget
from logos_engine.structured import obj, strings
from logos_engine.testing.backoff import Backoff


def answer_is_ok(out: Out, trace) -> list[str]:
    return [] if out.answer == "ok" else [f"answer {out.answer!r} is not ok"]


def text(content: str, **kwargs) -> Reply:
    return Reply(content=content, usage=USAGE, **kwargs)


async def call(host, **overrides):
    arguments = {
        "role": "stage",
        "system": "s",
        "task": "t",
        "finish": Finish(Out, answer_is_ok),
        "key": "c",
    }
    return await run_call(host, "c", **{**arguments, **overrides})


async def test_a_rejected_answer_is_repaired_with_its_problems():
    llm = ScriptLLM([accept("no"), accept("ok")])
    host = Host(llm, MemoryLogStore())
    result = await call(host)
    assert result.stopped == "finished" and result.output == Out(answer="ok")
    returned = llm.sent[1][-1]
    assert returned["role"] == "tool" and "is not ok" in returned["content"]
    assert result.trace.rejections == [["answer 'no' is not ok"]]
    assert host.events == []  # a call emits no activity; its log is its record


async def test_only_the_answer_tool_is_offered_and_no_final_notice_is_added():
    llm = ScriptLLM([accept("ok")])
    offered = []
    original = llm.complete

    def complete(messages, tools, **kwargs):
        offered.append([t["function"]["name"] for t in tools])
        return original(messages, tools, **kwargs)

    llm.complete = complete
    await call(Host(llm, MemoryLogStore()), repairs=0)
    assert offered == [["finish"]]
    assert [m["role"] for m in llm.sent[0]] == ["system", "user"]
    assert "tool_choice" not in llm.kwargs[0]  # the client's default (required) applies


def lenient_at_the_end(out: Out, trace) -> list[str]:
    return [] if trace.final else ["not yet"]


async def test_the_last_try_can_be_more_lenient_by_reading_trace_final():
    llm = ScriptLLM([accept("a"), accept("b"), accept("c")])
    result = await call(Host(llm, MemoryLogStore()), finish=Finish(Out, lenient_at_the_end))
    assert result.output == Out(answer="c") and llm.calls == 3


async def test_identical_rejections_do_not_cut_the_lenient_last_try_short():
    llm = ScriptLLM([accept("a")] * 4)
    finish = Finish(Out, lenient_at_the_end)
    result = await call(Host(llm, MemoryLogStore()), finish=finish, repairs=3)
    assert result.stopped == "finished" and llm.calls == 4


async def test_a_turn_without_an_answer_still_leaves_the_last_try_final():
    llm = ScriptLLM([text("thinking aloud"), accept("b")])
    finish = Finish(Out, lenient_at_the_end)
    result = await call(Host(llm, MemoryLogStore()), finish=finish, repairs=1)
    assert result.output == Out(answer="b")


async def test_a_cancelled_call_is_still_charged_when_the_provider_replies():
    started, release = threading.Event(), threading.Event()

    class Slow:
        max_tokens = 1

        def complete(self, messages, tools, **kwargs):
            started.set()
            release.wait(5)
            return accept("ok")

    host = Host(Slow(), MemoryLogStore())
    task = asyncio.create_task(call(host))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert host.budget.used == 0
    release.set()
    pause = Backoff()
    with suppress(TimeoutError):  # the worker thread charges once the reply arrives
        async with asyncio.timeout(1):
            while not host.budget.used:
                await pause()
    assert host.budget.used == 30


async def test_repairs_run_out():
    llm = ScriptLLM([accept("a"), accept("b")])
    result = await call(Host(llm, MemoryLogStore()), repairs=1)
    assert result.output is None and result.stopped == "rejected"
    assert result.problems == ["answer 'b' is not ok"]


async def test_a_text_answer_sends_no_tool_and_repairs_in_a_user_turn():
    llm = ScriptLLM([text('```json\n{"answer": "no"}\n```'), text('Here: {"answer": "ok"} done')])
    result = await call(
        Host(llm, MemoryLogStore()), finish=Finish(Out, answer_is_ok, from_text=json_object)
    )
    assert result.output == Out(answer="ok")
    assert llm.kwargs[0]["response_format"] == {"type": "json_object"}
    second = llm.sent[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"].startswith("```json") and "tool_calls" not in second[2]
    assert "is not ok" in second[3]["content"] and "JSON object only" in second[3]["content"]


async def test_a_text_answer_that_does_not_parse_is_a_rejection():
    llm = ScriptLLM([text("I cannot"), text('{"answer": "ok"}')])
    logs = MemoryLogStore()
    result = await call(Host(llm, logs), finish=Finish(Out, answer_is_ok, from_text=json_object))
    assert result.output == Out(answer="ok")
    assert "no JSON object" in result.trace.rejections[0][0]
    answers = [r for r in logs.read("c") if r["op"] == "tool"]
    assert [r["accepted"] for r in answers] == [False, True]  # metrics count it as a rejection


async def test_a_cut_text_answer_says_so():
    llm = ScriptLLM([text('{"answer": "o', finish_reason="length"), text('{"answer": "ok"}')])
    result = await call(
        Host(llm, MemoryLogStore()), finish=Finish(Out, answer_is_ok, from_text=json_object)
    )
    assert result.output == Out(answer="ok")
    assert "output limit" in llm.sent[1][-1]["content"]


async def test_a_text_answer_takes_no_tools():
    from agent_support import searcher

    from logos_engine import SpecError, run_agent

    with pytest.raises(SpecError):
        await run_agent(
            Host(ScriptLLM([]), MemoryLogStore()),
            "a",
            role="stage",
            system="s",
            task="t",
            tools=[searcher()],
            finish=Finish(Out, answer_is_ok, from_text=json_object),
        )


async def test_a_rerun_replays_the_answer_without_a_model_call():
    logs = MemoryLogStore()
    llm = ScriptLLM([accept("no"), accept("ok")])
    await call(Host(llm, logs))
    again = await call(Host(llm, logs))
    assert again.output == Out(answer="ok") and again.metrics["replayed"] and llm.calls == 2
    (record,) = [r for r in logs.read("c") if r["op"] == "invoke_agent"]
    assert record["kind"] == "call"


async def test_other_call_options_are_another_call():
    logs = MemoryLogStore()
    llm = ScriptLLM([accept("ok"), accept("ok")])
    await call(Host(llm, logs), call_options={"temperature": 0.0})
    await call(Host(llm, logs), call_options={"temperature": 0.7})
    assert llm.calls == 2


def test_identical_calls_of_one_step_run_each_keep_a_log():
    budget = TokenBudget(10**6, name="stage")
    logs = MemoryLogStore()
    llm = ScriptLLM([accept("ok"), accept("ok")])

    def run(host):
        return [
            run_call_blocking(
                host, "c", role="stage", system="s", task="t", finish=Finish(Out, answer_is_ok)
            )
            for _ in range(2)
        ]

    first = StandaloneHost(llm, budget=budget, usage=UsageMeter(budget=budget), logs=logs)
    assert [r.metrics["replayed"] for r in run(first)] == [False, False]
    assert len(logs.logs) == 2 and llm.calls == 2  # key and key~1
    rerun = StandaloneHost(llm, budget=budget, usage=UsageMeter(budget=budget), logs=logs)
    assert [r.metrics["replayed"] for r in run(rerun)] == [True, True]
    assert llm.calls == 2


async def test_a_provider_error_is_returned_with_its_type():
    error = ProviderRejected("HTTP 400")
    result = await call(Host(ScriptLLM([error]), MemoryLogStore()))
    assert result.stopped == "error" and result.error is error


async def test_a_reply_without_the_answer_tool_uses_a_try():
    llm = ScriptLLM([text("thinking aloud"), accept("ok")])
    result = await call(Host(llm, MemoryLogStore()), repairs=1)
    assert result.output == Out(answer="ok") and llm.calls == 2


@pytest.mark.parametrize(
    ("reply", "found"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n{"a": 1}\n```', {"a": 1}),
        ('Sure. {"a": {"b": 2}} Hope it helps.', {"a": {"b": 2}}),
    ],
)
def test_json_object_reads_the_object_a_reply_holds(reply, found):
    assert json_object(reply) == found


@pytest.mark.parametrize("reply", ["", "no json", "[1, 2]", '{"a": '])
def test_json_object_rejects_a_reply_without_an_object(reply):
    with pytest.raises(ValueError):
        json_object(reply)


@pytest.mark.parametrize("error", [BudgetExhausted("used up"), StageCapReached("cap")])
async def test_a_spent_budget_propagates(error):
    with pytest.raises(type(error)):
        await call(Host(ScriptLLM([error]), MemoryLogStore()))


@pytest.mark.parametrize("arguments", ['{"answer": NaN}', '{"answer": Infinity}'])
async def test_a_non_json_constant_is_a_rejection(arguments):
    bad = Reply(tool_calls=(ToolCall("c", "finish", arguments),), usage=USAGE)
    result = await call(Host(ScriptLLM([bad, accept("ok")]), MemoryLogStore()))
    assert result.output == Out(answer="ok")
    assert "not valid JSON" in result.trace.rejections[0][0]


def test_json_object_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        json_object('{"a": NaN}')


async def test_an_answer_schema_without_properties_is_a_spec_error():
    class Empty(BaseModel):
        pass

    with pytest.raises(SpecError):
        await call(Host(ScriptLLM([]), MemoryLogStore()), finish=Finish(Empty, lambda o, t: []))


async def test_an_empty_system_prompt_sends_no_system_message():
    llm = ScriptLLM([accept("ok")])
    await call(Host(llm, MemoryLogStore()), system="")
    assert [m["role"] for m in llm.sent[0]] == ["user"]


def test_schema_helpers():
    assert obj({"a": strings()}, ["a"])["properties"]["a"]["type"] == "array"
