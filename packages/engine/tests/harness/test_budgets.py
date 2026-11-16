"""The time limits of a stage hold: the stage clock leaves out the researcher's thinking time, a
task ends on its own time limit, a stage past its limit leaves its red items as gaps, and a call
past its limit is cut at the client, which frees its slot."""

import asyncio
import http.server
import threading
import time
from dataclasses import replace

import httpx
import pytest
from agent_support import Host
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine import AgentLimits, Finish, MemoryLogStore
from logos_engine.agent import run_agent
from logos_engine.harness import (
    ActionPipeline,
    Budgets,
    CallSpec,
    HarnessSettings,
    ItemState,
    Workspace,
    call,
    work,
)
from logos_engine.harness.clock import StageClock
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import LIMIT_GAP, TIME_LIMIT, Repaired
from logos_engine.llm import CallLimiter, LLMConfig, OpenAIClient
from logos_engine.provider import CallDeadline, ProviderUnavailable

from .toy_engine import GOOD_REPLIES, STUBBORN_REPLIES, TOY, GreetingArgs, ToyCtx


class Ticking:
    """A clock that moves ``step`` seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_the_stage_clock_leaves_out_the_time_a_question_waited():
    class Host:
        gate_wait_s = 0.0

    host, wall = Host(), Ticking(0.0)
    clock = StageClock(host, already=5.0, now=lambda: wall.now)
    wall.now = 100.0
    host.gate_wait_s = 60.0
    assert clock.active_s() == pytest.approx(45.0)  # 5 earlier, 100 wall, 60 thinking
    assert clock.over(45.0) and not clock.over(46.0) and not clock.over(None)


def _pipeline(ctx, ws):
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


async def test_a_task_past_its_time_limit_stops_with_time_before_its_next_model_call():
    ctx = ToyCtx(STUBBORN_REPLIES, budget=100_000)
    result = await run_agent(
        ctx,
        "repair-greeting",
        role="stage",
        system="s",
        task="t",
        tools=[],
        finish=Finish(Repaired, lambda out, trace: ["not yet"]),
        limits=AgentLimits(max_turns=50),
        time_limit_s=2.5,
        clock=Ticking(1.0),
    )
    assert result.stopped == "time" and "2.5 s" in result.reason
    assert 0 < ctx.llm_calls < 50


async def test_a_stage_past_its_time_limit_leaves_its_red_items_as_gaps_and_starts_no_task():
    for enforce, calls in ((True, 0), (False, 2)):
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ctx.settings = HarnessSettings(enforce_budgets=enforce)
        ws = Workspace(ctx)
        spec = replace(TOY, budgets=Budgets(stage_s=0))
        status = await work(ctx, spec, ws, _pipeline(ctx, ws))
        assert ctx.llm_calls == calls
        if enforce:
            assert status["greeting"].state is ItemState.red
            assert TIME_LIMIT.format(seconds=0) in status["greeting"].reason
            assert status["greeting"].reason.endswith(LIMIT_GAP)
        else:  # the control: the same stage without enforcement repairs the item
            assert status["greeting"].state is ItemState.green


async def test_a_stage_past_its_time_limit_makes_the_call_an_item_names_for_the_limit():
    """The call an item names for the end of the stage is made once, with no agent task, before
    the item would become a gap; the control without it leaves the item a gap."""
    for named, state in ((True, ItemState.green), (False, ItemState.red)):
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ctx.settings = HarnessSettings(enforce_budgets=True)
        ws = Workspace(ctx)
        item = replace(
            TOY.contract[0],
            at_time_limit=(lambda _ws: ("set_greeting", GreetingArgs(text="Hello at the limit")))
            if named
            else None,
        )
        spec = replace(TOY, contract=[item], budgets=Budgets(stage_s=0))
        status = await work(ctx, spec, ws, _pipeline(ctx, ws))
        assert ctx.llm_calls == 0
        assert status["greeting"].state is state
        if named:
            assert ws.get("greeting") == {"text": "Hello at the limit"}
        else:
            assert TIME_LIMIT.format(seconds=0) in status["greeting"].reason


async def test_the_call_at_the_time_limit_is_made_after_the_calls_by_code_ran_out():
    """A call by code refused earlier for the same reason never stops the call at the limit."""
    from logos_engine.harness.contract import ItemStatus
    from logos_engine.harness.loop import _CODE_CALLS, _call_by_code, bound_workspace

    greeting = GreetingArgs(text="Hello at the limit")
    for at_limit, made in ((True, True), (False, False)):  # the call by code is the control
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ws = Workspace(ctx)
        item = replace(
            TOY.contract[0],
            by_code=lambda _ws: ("set_greeting", greeting),
            at_time_limit=lambda _ws: ("set_greeting", greeting),
        )
        red = ItemStatus(key=item.key, state=ItemState.red, reason="no greeting")
        coded = {item.key: [red.reason] * _CODE_CALLS}
        tools = [ht.tool for ht in TOY.tools]
        with bound_workspace(ws):
            await _call_by_code(ctx, item, red, ws, tools, _pipeline(ctx, ws), coded, at_limit)
        assert (ws.get("greeting") == {"text": "Hello at the limit"}) is made


async def test_a_repair_task_gets_the_task_limit_of_the_stage():
    ctx = ToyCtx(STUBBORN_REPLIES, budget=100_000)
    ctx.settings = HarnessSettings(enforce_budgets=True, item_max_attempts=1)
    ws = Workspace(ctx)
    spec = replace(TOY, budgets=Budgets(task_s=0))
    await work(ctx, spec, ws, _pipeline(ctx, ws))
    (done,) = [e for e in ctx.events if e["type"] == "toy.agent.done"]
    assert done["stopped"] == "time" and ctx.llm_calls == 0


# -- the limit of one call is cut at the client --------------------------------------------------


class _Slow(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
        time.sleep(3)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args) -> None:
        return


@pytest.fixture
def slow_gateway():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_a_call_past_its_limit_is_cut_at_the_client_and_its_slot_is_freed(slow_gateway):
    limiter = CallLimiter()
    cfg = LLMConfig(base_url=slow_gateway, model="m", retry_base_delay=0)
    client = OpenAIClient(cfg, "test-key", limiter=limiter)
    started = time.monotonic()
    with pytest.raises(CallDeadline):
        client.complete([{"role": "user", "content": "hi"}], [], deadline_sec=0.3)
    assert time.monotonic() - started < 2.5  # the request was cut, not waited out
    assert limiter._in_flight == 0
    client.close()


def _client(handler, limiter: CallLimiter | None = None, **cfg) -> OpenAIClient:
    config = LLMConfig(base_url="http://m/v1", model="m", retry_base_delay=0.0, **cfg)
    return OpenAIClient(config, "test-key", transport=httpx.MockTransport(handler), limiter=limiter)


def test_an_outage_that_runs_into_the_call_limit_pauses_the_run_and_is_no_timeout():
    def unavailable(request):
        time.sleep(0.05)
        return httpx.Response(503)

    client = _client(unavailable, max_retries=50)
    with pytest.raises(ProviderUnavailable):  # a timeout of the call would be CallDeadline
        client.complete([{"role": "user", "content": "hi"}], [], deadline_sec=0.3)


ANSWER = {
    "choices": [{"message": {"content": "done"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}


def test_the_wait_for_a_slot_counts_toward_the_call_limit():
    posts: list[int] = []

    def answer(request):
        posts.append(1)
        return httpx.Response(200, json=ANSWER)

    limiter = CallLimiter()
    limiter.acquire(1)  # another call holds the only slot for a second
    holder = threading.Timer(1.0, limiter.release)
    holder.start()
    client = _client(answer, limiter, max_concurrent_model_calls=1)
    started = time.monotonic()
    with pytest.raises(CallDeadline):
        client.complete([{"role": "user", "content": "hi"}], [], deadline_sec=0.3)
    assert time.monotonic() - started < 0.9 and posts == []
    holder.join()


async def test_a_call_that_gives_up_on_its_limit_holds_no_slot_of_the_limiter(slow_gateway):
    limiter = CallLimiter()
    limiter.acquire(1)  # another call holds the only slot for half a second
    holder = threading.Timer(0.5, limiter.release)
    holder.start()
    cfg = LLMConfig(
        base_url=slow_gateway, model="m", retry_base_delay=0, max_concurrent_model_calls=1
    )
    client = OpenAIClient(cfg, "test-key", limiter=limiter)
    host = Host(client, MemoryLogStore())
    spec = CallSpec("say_word", (), "the word of code stands", timeout_s=0.6)
    finish = Finish(Repaired, lambda out, trace: [])
    assert await call(host, spec, role="stage", system="s", task="t", finish=finish) is None
    gave_up = time.monotonic()
    while limiter._in_flight and time.monotonic() - gave_up < 0.15:
        await asyncio.sleep(0.01)
    assert limiter._in_flight == 0  # the request ended with the caller, not after it
    holder.join()
    client.close()


def test_a_request_cut_by_the_clients_own_deadline_is_an_outage_not_a_timeout(slow_gateway):
    cfg = LLMConfig(
        base_url=slow_gateway, model="m", retry_base_delay=0, deadline_sec=0.3, max_retries=0
    )
    client = OpenAIClient(cfg, "test-key")
    with pytest.raises(ProviderUnavailable):  # the caller's limit of 5 s did not cut it
        client.complete([{"role": "user", "content": "hi"}], [], deadline_sec=5)
    client.close()


async def test_a_task_cut_by_a_pause_resumes_before_the_stage_ends_on_its_time_limit():
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ctx.settings = HarnessSettings(enforce_budgets=True)
    # the step stopped inside a repair task, which may hold an action the researcher answered
    state = HarnessState(
        prelude_done=True,
        pending={
            "item": "greeting",
            "attempt": 1,
            "task": "Fix the greeting.",
            "max_tokens": 1_000,
            "max_turns": 5,
            "used_before": 0,
            "entries_before": 0,
        },
    )
    journal = Journal(ctx, state, persist=False)
    ws = Workspace(ctx, journal)
    spec = replace(TOY, budgets=Budgets(stage_s=0))
    status = await work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    assert ctx.llm_calls > 0  # the task ran to its end
    assert status["greeting"].state is ItemState.green
