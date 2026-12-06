"""A resumed agent continues with everything it had before the pause (ask count, budget,
trace, rejections, call memo, turn count). The state is the agent's log."""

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
    language = "en"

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


async def test_a_repeated_read_of_an_unchanged_object_is_a_pointer_and_a_changed_one_is_whole():
    held = {"value": "first"}

    def look(ctx, args: Q):
        return {"value": held["value"]}

    def change(ctx, args: Q):
        held["value"] = "second"
        return {"ok": True}

    tools = [
        Tool("look", "look", Q, look, memo=False, unchanged_pointer=True),
        Tool("change", "change", Q, change, mutates=True),
    ]
    call = ("look", {"query": "x"})
    ctx = StubCtx(
        MemoryLogStore(),
        [
            tool_reply(call),
            tool_reply(call),
            tool_reply(("change", {"query": "x"})),
            tool_reply(call),
            tool_reply(("finish", {"ids": []})),
        ],
    )
    result = await go(ctx, tools)
    looked = [c.result_summary for c in result.trace.calls if c.tool == "look"]
    assert "first" in looked[0]
    assert "unchanged" in looked[1]
    assert "second" in looked[2]
