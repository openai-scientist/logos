"""A resumed agent continues with everything it had before the pause (ask count, budget,
trace, rejections, call memo, turn count), and an accepted finish survives a pause at its last
emit. The state is the agent's log."""

import pytest
from logos_contract import ModelConfig, ModelRole
from pydantic import BaseModel

from logos_engine import AgentLimits, Finish, Tool, Trace, UsageMeter, observe, run_agent
from logos_engine.budget import TokenBudget
from logos_engine.context import Answer, RunInterrupted
from logos_engine.host import MemoryLogStore
from logos_engine.testing import FakeLLMFactory, tool_reply


class Q(BaseModel):
    query: str


class Ids(BaseModel):
    ids: list[str]


def only_seen(out: Ids, trace: Trace) -> list[str]:
    unseen = sorted(set(out.ids) - trace.seen("papers"))
    return [f"unseen ids: {', '.join(unseen)}"] if unseen else []


FINISH = Finish(Ids, only_seen)


def ask(question: str):
    return (
        "ask_user",
        {
            "question": question,
            "options": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
            "recommended": "a",
            "why": "unsure",
        },
    )


class RecordingBudget(TokenBudget):
    children: list[TokenBudget]

    def child(self, name, cap, *, used=0):
        made = super().child(name, cap, used=used)
        self.children.append(made)
        return made


class StubCtx:
    engine_key = "demo"

    def __init__(self, logs, replies, pause_on_ask=None, pause_on_emit=None):
        self.logs = logs  # what survives a pause: the agent logs
        self.factory = FakeLLMFactory(tool_replies={"stage": replies})
        self.budget = RecordingBudget(10**9, name="stage")
        self.budget.children = []
        self.usage = UsageMeter(budget=self.budget)
        self.client = None
        self.asks_used = 0
        self.asked_at: list[int] = []
        self.pause_on_ask, self.pause_on_emit = pause_on_ask, pause_on_emit

    def llm_tools(self, role):
        if self.client is None:
            config = ModelConfig(provider="openai_compatible", model="m")
            self.client = self.factory(ModelRole(role), config, self.usage)
        return self.client

    def emit(self, activity_type, payload, summary=None):
        if activity_type == self.pause_on_emit:
            raise RunInterrupted("paused")

    def checkpoint(self):
        pass

    async def ask_async(self, question, options, recommended, why):
        self.asked_at.append(self.asks_used)
        if question == self.pause_on_ask:
            raise RunInterrupted("paused")
        self.asks_used += 1
        return Answer(option_id="a", label="A", text="", by="researcher")

    def agent_logs(self):
        return self.logs


def make_tools(runs):
    def search(ctx, args: Q):
        runs.append(args.query)
        observe("papers", ["p1"])
        return {"hits": ["p1"]}

    return [Tool("search", "search", Q, search)]


async def go(ctx, tools, limits=AgentLimits(), **kwargs):  # noqa: B008 - frozen
    return await run_agent(
        ctx,
        "picker",
        role="stage",
        system="s",
        task="t",
        tools=tools,
        finish=FINISH,
        limits=limits,
        ask_user=True,
        **kwargs,
    )


async def test_resume_after_an_ask_keeps_all_five_values():
    logs, runs = MemoryLogStore(), []
    tools = make_tools(runs)
    first = StubCtx(
        logs,
        [
            tool_reply(("search", {"query": "x"}), ask("Q1")),
            tool_reply(("finish", {"ids": ["zzz"]}), ask("Q2")),  # rejected, then the pause
        ],
        pause_on_ask="Q2",
    )
    with pytest.raises(RunInterrupted):
        await go(first, tools, max_rejections=2)
    assert first.asks_used == 1

    second = StubCtx(logs, [tool_reply(("search", {"query": "x"}), ("finish", {"ids": ["zzz"]}))])
    result = await go(second, tools, max_rejections=2)

    assert second.asked_at == [1]  # ask count: Q2 is the second ask, as before the pause
    assert second.budget.children[0].used == 45  # budget: 30 before the pause + 15 after
    assert result.trace.seen("papers") == {"p1"}  # trace: kept from before the pause
    assert result.stopped == "rejected"  # rejections: 1 before + 1 after = max_rejections
    assert runs == ["x"]  # memo: the repeated search is answered with a pointer
    assert "repeated" in [c for c in result.trace.calls if c.tool == "search"][-1].result_summary
    assert result.metrics["resumed"] is True


async def test_max_turns_counts_the_turns_of_the_whole_task_resumed_ones_included():
    logs = MemoryLogStore()
    tools = make_tools([])
    limits = AgentLimits(max_turns=3)
    first = StubCtx(logs, [tool_reply(ask("Q1"))], pause_on_ask="Q1")
    with pytest.raises(RunInterrupted):
        await go(first, tools, limits)  # turn 1 is logged, its ask is not answered
    # the caller passes the same limit again: two turns are left, and the last one may still finish
    second = StubCtx(
        logs, [tool_reply(("search", {"query": "x"})), tool_reply(("finish", {"ids": ["p1"]}))]
    )
    result = await go(second, tools, limits)
    assert result.stopped == "finished" and second.client.messages[0][-1]["role"] == "tool"

    # a task that would need a fourth turn stops at three: the first turn is not forgotten
    other = MemoryLogStore()
    paused = StubCtx(other, [tool_reply(ask("Q1"))], pause_on_ask="Q1")
    with pytest.raises(RunInterrupted):
        await go(paused, tools, limits)
    rerun = StubCtx(other, [tool_reply(("search", {"query": f"y{i}"})) for i in range(5)])
    result = await go(rerun, tools, limits)
    assert result.stopped == "turns" and len(rerun.client.messages) == 2


async def test_an_accepted_finish_survives_a_pause_at_the_done_event():
    logs = MemoryLogStore()
    tools = make_tools([])
    first = StubCtx(
        logs,
        [
            tool_reply(("search", {"query": "x"}), ask("Q1")),
            tool_reply(("finish", {"ids": ["p1"]})),
        ],
        pause_on_emit="demo.agent.done",
    )
    # the pause raised by the last emit is held back: the accepted answer is returned
    result = await go(first, tools)
    assert result.stopped == "finished" and result.output.ids == ["p1"]
    # the rerun answers from the log: no model call
    second = StubCtx(logs, [])
    again = await go(second, tools)
    assert again.output.ids == ["p1"] and again.metrics["replayed"] is True
    assert second.client is None or second.client.messages == []


async def test_an_error_result_is_not_memoised():
    calls = []

    def flaky(ctx, args: Q):
        calls.append(args.query)
        return {"error": "index offline"} if len(calls) == 1 else {"hits": []}

    ctx = StubCtx(
        MemoryLogStore(),
        [
            tool_reply(("flaky", {"query": "x"})),
            tool_reply(("flaky", {"query": "x"})),
            tool_reply(("finish", {"ids": []})),
        ],
    )
    result = await go(ctx, [Tool("flaky", "f", Q, flaky)])
    assert result.stopped == "finished" and calls == ["x", "x"]
