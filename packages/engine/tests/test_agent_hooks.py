"""The optional ``run_agent`` hooks that let exd and the PI run on the one loop."""

import pytest
from logos_contract import ModelConfig, ModelRole
from pydantic import BaseModel

from logos_engine import AgentLimits, Finish, Reply, Tool, Trace, UsageMeter, observe, run_agent
from logos_engine.agent import AgentObserver
from logos_engine.budget import BudgetExhausted, TokenBudget
from logos_engine.testing import FakeLLMFactory, tool_reply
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


async def go(ctx):
    return await run(ctx)


async def run(ctx, *, finish=FINISH, tools=TOOLS, limits=None, **hooks):
    return await run_agent(
        ctx,
        "picker",
        role="stage",
        system="s",
        task="t",
        tools=tools,
        finish=finish,
        limits=limits or AgentLimits(),
        **hooks,
    )


async def test_finish_name_is_used_for_the_terminal_tool():
    ctx = StubCtx([tool_reply(("submit", {"ids": []}))])
    result = await run(ctx, finish_name="submit")
    assert result.stopped == "finished" and result.output.ids == []
    with pytest.raises(Exception, match="submit"):
        await run(StubCtx([]), tools=[Tool("submit", "x", Q, lambda c, a: 1)], finish_name="submit")
    # a tool called "finish" is allowed once the terminal tool has another name
    await run(
        StubCtx([tool_reply(("submit", {"ids": []}))]),
        tools=[Tool("finish", "x", Q, lambda c, a: 1)],
        finish_name="submit",
    )


async def test_finish_name_in_final_turn_notice():
    ctx = StubCtx([tool_reply(("submit", {"ids": []}))])
    ctx.llm_tools("stage").max_tokens = 10
    await run(ctx, finish_name="submit", limits=AgentLimits(max_tokens=5))
    assert "submit" in ctx.client.messages[0][-1]["content"]


async def test_run_agent_uses_its_budget():
    replies = [tool_reply(("search", {"query": "sleep"}), usage=(10, 5))]
    ctx = StubCtx(replies)
    ctx.llm_tools("stage").max_tokens = 10
    task = ctx.budget.child("task", 100, used=95)  # a resumed task: 95 spent before the pause
    result = await run(ctx, limits=AgentLimits(max_tokens=10**6), budget=task)
    assert result.stopped == "tokens"  # 95 + 15 > 100
    assert "Budget nearly used" in ctx.client.messages[0][-1]["content"]  # projection counts them
    assert ctx.usage.snapshot()["stage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_tokens": 0,
    }
    assert (task.used, ctx.budget.used) == (110, 15)  # the stage root holds only the new tokens
    base = StubCtx(replies)
    base.llm_tools("stage").max_tokens = 10
    assert (await run(base, limits=AgentLimits(max_tokens=100, max_turns=2))).stopped == "turns"


async def test_without_a_budget_the_agent_gets_a_child_of_the_stage():
    ctx = StubCtx([tool_reply(("search", {"query": "sleep"}), usage=(10, 5))])
    ctx.llm_tools("stage").max_tokens = 10
    result = await run(ctx, limits=AgentLimits(max_tokens=20, max_turns=5))
    assert result.stopped == "tokens"  # the child's cap is limits.max_tokens
    assert ctx.budget.used == 30


async def test_a_stage_budget_error_from_the_model_call_reaches_the_runner():
    def refuse(messages, tools):
        raise BudgetExhausted("used up")

    ctx = StubCtx([tool_reply(("search", {"query": "sleep"}))])
    ctx.llm_tools("stage").complete = refuse
    with pytest.raises(BudgetExhausted):
        await run(ctx)


async def test_max_rejections_stops_with_rejected():
    ctx = StubCtx([tool_reply(("finish", {"ids": ["p9"]}))])
    result = await run(ctx, max_rejections=2)
    assert result.stopped == "rejected" and result.output is None
    assert result.problems == ["unseen ids: p9"]
    assert len(result.trace.calls) == 2


async def test_validate_replaces_schema_and_check():
    seen = []

    def validate(args, trace):
        seen.append(args)
        if "bad" in args:
            return None, ["bad is not allowed"]
        return Ids(ids=["from-validate"]), []

    finish = Finish(Ids, lambda o, t: ["check must not run"], validate=validate)
    ctx = StubCtx([tool_reply(("finish", {"bad": 1})), tool_reply(("finish", {"free": "form"}))])
    result = await run(ctx, finish=finish)
    assert result.stopped == "finished" and result.output.ids == ["from-validate"]
    assert seen == [{"bad": 1}, {"free": "form"}]
    rejected = [m for m in ctx.client.messages[1] if m["role"] == "tool"][-1]
    assert "bad is not allowed" in rejected["content"]

    # an output together with problems is a rejection
    finish = Finish(Ids, lambda o, t: [], validate=lambda a, t: (Ids(ids=[]), ["no"]))
    result = await run(StubCtx([tool_reply(("finish", {}))]), finish=finish, max_rejections=1)
    assert result.stopped == "rejected" and result.problems == ["no"]


async def test_raw_parameters_tool_gets_a_dict():
    got = []
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
    tool = Tool("raw", "raw", dict, lambda ctx, args: got.append(args) or {"n": args["x"]}, schema)
    finish_schema = {"type": "object", "properties": {"ids": {"type": "array"}}}
    finish = Finish(Ids, lambda o, t: [], parameters=finish_schema)
    sent = []

    ctx = StubCtx([tool_reply(("raw", {"x": 3})), tool_reply(("finish", {"ids": []}))])
    llm = ctx.llm_tools("stage")
    original = llm.complete

    def spy(messages, tools):
        sent.append(tools)
        return original(messages, tools)

    llm.complete = spy
    result = await run(ctx, tools=[tool], finish=finish)
    assert result.stopped == "finished" and got == [{"x": 3}]
    by_name = {t["function"]["name"]: t["function"]["parameters"] for t in sent[0]}
    assert by_name == {"raw": schema, "finish": finish_schema}
    assert '"n": 3' in [m for m in ctx.client.messages[1] if m["role"] == "tool"][0]["content"]


async def test_observer_sees_each_reply_and_tool():
    log = []

    class Obs(AgentObserver):
        def before_call(self, turn, messages):
            log.append(("before", turn, len(messages)))

        def after_reply(self, turn, reply, llm):
            log.append(("reply", turn, isinstance(reply, Reply), llm is ctx.client))

        def after_tool(self, turn, call, args, result, ok):
            log.append(("tool", turn, call.name, args, ok))

        def tool_result_text(self, call, result):
            return "custom" if call.name == "search" else None

    ctx = StubCtx(
        [tool_reply(("search", {"query": "sleep"})), tool_reply(("finish", {"ids": ["p1"]}))]
    )
    result = await run(ctx, observer=Obs())
    assert result.stopped == "finished"
    assert log == [
        ("before", 1, 2),
        ("reply", 1, True, True),
        ("tool", 1, "search", {"query": "sleep"}, True),
        ("before", 2, 4),
        ("reply", 2, True, True),
        ("tool", 2, "finish", {"ids": ["p1"]}, True),
    ]
    assert [m for m in ctx.client.messages[1] if m["role"] == "tool"][0]["content"] == "custom"


async def test_defaults_unchanged():
    ctx = StubCtx(
        [tool_reply(("search", {"query": "sleep"})), tool_reply(("finish", {"ids": ["p1", "p3"]}))]
    )
    result = await go(ctx)
    plain = [(c.turn, c.tool, c.args, c.ok) for c in result.trace.calls]
    assert plain == [
        (1, "search", {"query": "sleep"}, True),
        (2, "finish", {"ids": ["p1", "p3"]}, True),
    ]
    assert result.stopped == "finished" and result.problems == []
    assert [t for t, _ in ctx.events][-1] == "demo.agent.done"


async def test_async_validate_is_awaited():
    async def validate(args, trace):
        return Ids(ids=["async"]), []

    finish = Finish(Ids, lambda o, t: ["check must not run"], validate=validate)
    result = await run(StubCtx([tool_reply(("finish", {}))]), finish=finish)
    assert result.stopped == "finished" and result.output.ids == ["async"]


def _counting(name, **kw):
    runs = []
    tool = Tool(
        name,
        name,
        dict,
        lambda ctx, args: runs.append(args) or {"n": len(runs)},
        {"type": "object", "properties": {}},
        **kw,
    )
    return tool, runs


async def test_a_tool_without_memo_runs_each_identical_call():
    check, runs = _counting("check", memo=False)
    replies = [
        tool_reply(("check", {})),
        tool_reply(("check", {})),
        tool_reply(("finish", {"ids": []})),
    ]
    result = await run(StubCtx(replies), tools=[check], finish=Finish(Ids, lambda o, t: []))
    assert result.stopped == "finished" and len(runs) == 2


async def test_a_mutating_tool_makes_earlier_calls_run_again():
    read, reads = _counting("read")
    write, _ = _counting("write", mutates=True)
    replies = [
        tool_reply(("read", {})),
        tool_reply(("read", {})),  # answered with a pointer
        tool_reply(("write", {})),
        tool_reply(("read", {})),  # runs again after the write
        tool_reply(("finish", {"ids": []})),
    ]
    result = await run(StubCtx(replies), tools=[read, write], finish=Finish(Ids, lambda o, t: []))
    assert result.stopped == "finished" and len(reads) == 2
