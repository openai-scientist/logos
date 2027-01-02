"""A plain structured call is ``run_agent`` with no tools: it is checked, repaired, logged and
replayed like an agent."""

import asyncio
import threading
from contextlib import suppress

import pytest
from agent_support import Host, Out, ScriptLLM, accept

from logos_engine import (
    BudgetExhausted,
    Finish,
    MemoryLogStore,
    StageCapReached,
    StandaloneHost,
    UsageMeter,
    run_call,
    run_call_blocking,
)
from logos_engine.budget import TokenBudget
from logos_engine.testing.backoff import Backoff


def answer_is_ok(out: Out, trace) -> list[str]:
    return [] if out.answer == "ok" else [f"answer {out.answer!r} is not ok"]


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


async def test_a_rerun_replays_the_answer_without_a_model_call():
    logs = MemoryLogStore()
    llm = ScriptLLM([accept("no"), accept("ok")])
    await call(Host(llm, logs))
    again = await call(Host(llm, logs))
    assert again.output == Out(answer="ok") and again.metrics["replayed"] and llm.calls == 2
    (record,) = [r for r in logs.read("c") if r["op"] == "invoke_agent"]
    assert record["kind"] == "call"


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


@pytest.mark.parametrize("error", [BudgetExhausted("used up"), StageCapReached("cap")])
async def test_a_spent_budget_propagates(error):
    with pytest.raises(type(error)):
        await call(Host(ScriptLLM([error]), MemoryLogStore()))
