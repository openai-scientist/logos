"""The generic agent loop: bounded, code-checked finish, never crashes the run."""

import pytest
from logos_contract import ModelConfig, ModelRole
from pydantic import BaseModel

from logos_engine import (
    AgentLimits,
    Finish,
    Reply,
    RunContext,
    SpecError,
    Tool,
    Trace,
    UsageMeter,
    observe,
    run_agent,
)
from logos_engine.budget import TokenBudget
from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec, tool_reply
from logos_engine.testing.sample import CORPUS


class Q(BaseModel):
    query: str


class Ids(BaseModel):
    ids: list[str]


def search(ctx, args: Q):
    hits = {k: v for k, v in CORPUS.items() if args.query.lower() in v.lower()}
    observe("papers", hits)
    return {"hits": hits}


def boom(ctx, args: Q):
    raise RuntimeError("index offline")


def only_seen(out: Ids, trace: Trace) -> list[str]:
    unseen = sorted(set(out.ids) - trace.seen("papers"))
    return [f"unseen ids: {', '.join(unseen)}"] if unseen else []


TOOLS = [Tool("search", "search titles", Q, search), Tool("boom", "always fails", Q, boom)]
FINISH = Finish(Ids, only_seen)


class StubCtx:
    """Just what run_agent touches: a client, usage, emit, checkpoint."""

    engine_key = "demo"

    def __init__(self, replies):
        self.factory = FakeLLMFactory(tool_replies={"stage": replies})
        self.budget = TokenBudget(10**9, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.events: list[tuple[str, dict]] = []
        self.client = None

    def llm_tools(self, role):
        if self.client is None:
            config = ModelConfig(provider="openai_compatible", model="m")
            self.client = self.factory(ModelRole(role), config, self.usage)
        return self.client

    def emit(self, activity_type, payload, summary=None):
        self.events.append((activity_type, payload))

    def checkpoint(self):
        pass


async def go(ctx, limits=None, tools=TOOLS):
    return await run_agent(
        ctx,
        "picker",
        role="stage",
        system="s",
        task={"t": 1},
        tools=tools,
        finish=FINISH,
        limits=limits or AgentLimits(),
    )


async def test_finish_ok_after_a_search():
    ctx = StubCtx(
        [tool_reply(("search", {"query": "sleep"})), tool_reply(("finish", {"ids": ["p1", "p3"]}))]
    )
    result = await go(ctx)
    assert result.stopped == "finished" and result.output.ids == ["p1", "p3"]
    assert [c.tool for c in result.trace.calls] == ["search", "finish"]
    assert result.trace.seen("papers") == {"p1", "p3"}
    assert ctx.usage.snapshot()["stage"] == {
        "input_tokens": 20,
        "output_tokens": 10,
        "cached_tokens": 0,
    }


async def test_finish_with_problems_then_retry_ok():
    ctx = StubCtx(
        [
            tool_reply(("search", {"query": "sleep"})),
            tool_reply(("finish", {"wrong": 1})),  # schema problem
            tool_reply(("finish", {"ids": ["p1"]})),
        ]
    )
    result = await go(ctx)
    assert result.stopped == "finished" and result.output.ids == ["p1"]
    rejected = [m for m in ctx.client.messages[2] if m["role"] == "tool"][-1]
    assert '"accepted": false' in rejected["content"] and "ids" in rejected["content"]


async def test_ids_not_seen_are_rejected_and_fed_back():
    ctx = StubCtx([tool_reply(("finish", {"ids": ["p9"]}))])
    result = await go(ctx, AgentLimits(max_turns=2))
    assert result.stopped == "turns" and result.output is None
    assert result.problems == ["unseen ids: p9"]
    rejected = [m for m in ctx.client.messages[1] if m["role"] == "tool"][-1]
    assert "unseen ids: p9" in rejected["content"]


async def test_turn_limit():
    ctx = StubCtx([tool_reply(("search", {"query": "sleep"}))])
    result = await go(ctx, AgentLimits(max_turns=3))
    assert result.stopped == "turns" and len(result.trace.calls) == 3


async def test_token_limit():
    ctx = StubCtx([tool_reply(("search", {"query": "sleep"}), usage=(60, 50))])
    result = await go(ctx, AgentLimits(max_tokens=200))
    assert result.stopped == "tokens" and result.output is None
    assert len(result.trace.calls) == 1  # the second reply crossed the cap before its tools ran


async def test_tool_exception_and_bad_args_go_to_the_model():
    ctx = StubCtx(
        [
            tool_reply(("boom", {"query": "x"}), ("search", {"nope": 1}), ("missing", {})),
            tool_reply(("finish", {"ids": []})),
        ]
    )
    result = await go(ctx)
    assert result.stopped == "finished"
    assert [c.ok for c in result.trace.calls] == [False, False, False, True]
    sent = [m["content"] for m in ctx.client.messages[1] if m["role"] == "tool"]
    assert "index offline" in sent[0] and "query" in sent[1] and "unknown tool" in sent[2]


async def test_unknown_usage_is_charged_at_max_tokens_with_an_activity():
    ctx = StubCtx([tool_reply(("finish", {"ids": []}), usage=None)])
    ctx.llm_tools("stage").max_tokens = 777
    result = await go(ctx)
    assert result.stopped == "finished"
    assert ctx.usage.snapshot()["stage"]["output_tokens"] == 777
    assert [t for t, _ in ctx.events if t == "demo.agent.usage_assumed"]


async def test_provider_error_is_a_result_not_a_crash():
    ctx = StubCtx([])  # the fake raises: no scripted replies
    result = await go(ctx)
    assert result.stopped == "error" and "model call failed" in result.problems[0]


async def test_activities_one_per_call_and_one_done():
    ctx = StubCtx(
        [tool_reply(("search", {"query": "sleep"})), tool_reply(("finish", {"ids": ["p1"]}))]
    )
    await go(ctx)
    events = [e for e in ctx.events if e[0] != "demo.agent.turn"]
    assert [t for t, _ in events] == ["demo.agent.tool", "demo.agent.tool", "demo.agent.done"]
    assert isinstance(events[0][1].pop("ms"), int)  # the time of the call, in milliseconds
    assert events[0][1] == {
        "agent": "picker",
        "turn": 1,
        "tool": "search",
        "args": '{"query": "sleep"}',
        "ok": True,
    }
    done = events[-1][1]
    assert {k: done[k] for k in ("agent", "stopped", "turns", "tokens")} == {
        "agent": "picker",
        "stopped": "finished",
        "turns": 2,
        "tokens": 30,
    }
    assert {
        "reason",
        "rejections",
        "tool_calls",
        "tool_errors",
        "memo_hits",
        "truncated_replies",
        "resumed",
        "replayed",
        "cached_tokens",
        "wall_ms",
    } <= set(done)
    assert done["tool_calls"] == 1 and done["reason"] == "accepted"


async def test_plain_text_reply_gets_a_nudge_and_counts_a_turn():
    ctx = StubCtx([Reply(content="hm"), tool_reply(("finish", {"ids": []}))])
    result = await go(ctx)
    assert result.stopped == "finished"
    assert "Plain-text" in ctx.client.messages[1][-1]["content"]


async def test_tool_name_clash_is_a_spec_error():
    with pytest.raises(SpecError):
        await go(StubCtx([]), tools=[Tool("finish", "x", Q, search)])


def test_llm_tools_names_a_client_without_tool_calling():
    class TextOnly:
        def complete(self, prompt):
            return "x"

    ctx = RunContext.__new__(RunContext)
    ctx._engine_key = "demo"
    ctx.llm = lambda role: TextOnly()
    with pytest.raises(SpecError, match="demo"):
        RunContext.llm_tools(ctx, "stage")


async def test_works_in_a_sync_step_through_the_real_runtime(tmp_path):
    factory = FakeLLMFactory(
        replies={"review": ["PASS"]},
        tool_replies={
            "stage": [
                tool_reply(("search", {"query": "memory"})),
                tool_reply(("finish", {"ids": ["p9"]})),  # never seen: rejected
                tool_reply(("finish", {"ids": ["p1", "p2"]})),
            ]
        },
    )
    hooks = SampleHooks(agent=True)
    harness = EngineHarness(sample_spec(hooks), tmp_path / "runs", client_factory=factory)
    await harness.start()
    try:
        run_id = await harness.create("auto")
        await harness.wait_phase(run_id, "published")
        await harness.wait_delivered(run_id)
        result = hooks.picked[0]
        assert result.stopped == "finished" and result.output.ids == ["p1", "p2"]
        tools = harness.platform.of_type("sample.agent.tool")
        assert [e.payload["tool"] for e in tools] == ["search", "finish", "finish"]
        assert harness.platform.of_type("sample.agent.done")[0].payload["stopped"] == "finished"
    finally:
        await harness.stop()
