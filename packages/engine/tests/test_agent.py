"""The generic agent loop: bounded, code-checked finish, never crashes the run."""

import pytest
from logos_contract import ModelConfig, ModelRole
from pydantic import BaseModel

from logos_engine import (
    AgentLimits,
    Finish,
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


def only_seen(out: Ids, trace: Trace) -> list[str]:
    unseen = sorted(set(out.ids) - trace.seen("papers"))
    return [f"unseen ids: {', '.join(unseen)}"] if unseen else []


TOOLS = [Tool("search", "search titles", Q, search)]
FINISH = Finish(Ids, only_seen)


class StubCtx:
    """Just what run_agent touches: a client, usage, emit, checkpoint."""

    engine_key = "demo"
    language = "en"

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


@pytest.mark.parametrize("cap", [None, 8])
@pytest.mark.parametrize("parallel", [False, True])
async def test_reads_use_the_budget_unless_a_caller_limits_the_turn(cap, parallel):
    ctx = StubCtx(
        [
            tool_reply(
                *(("search", {"query": f"missing-{i}"}) for i in range(8)),
                ("search", {"query": "sleep"}),
            ),
            tool_reply(("finish", {"ids": ["p1"] if cap is None else []})),
        ]
    )
    limits = AgentLimits() if cap is None else AgentLimits(max_calls_per_turn=cap)
    result = await run_agent(
        ctx,
        "picker",
        role="stage",
        system="s",
        task="read",
        tools=[Tool("search", "search titles", Q, search, read_only=True)],
        finish=FINISH,
        limits=limits,
        parallel_reads=parallel,
    )
    assert result.stopped == "finished"
    assert result.output.ids == (["p1"] if cap is None else [])
    assert result.trace.seen("papers") == ({"p1", "p3"} if cap is None else set())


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


@pytest.mark.parametrize("max_turns", [12, None])  # None: only the tokens bound the task
async def test_token_limit(max_turns):
    ctx = StubCtx([tool_reply(("search", {"query": "sleep"}), usage=(60, 50))])
    result = await go(ctx, AgentLimits(max_turns=max_turns, max_tokens=200))
    assert result.stopped == "tokens" and result.output is None
    assert len(result.trace.calls) == 1  # the second reply crossed the cap before its tools ran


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
