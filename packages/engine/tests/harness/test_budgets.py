"""The time limits of a stage hold: the stage clock leaves out the researcher's thinking time, a
task ends on its own time limit, a stage past its limit leaves its red items as gaps, and a call
past its limit is cut at the client, which frees its slot."""

import http.server
import threading
import time
from dataclasses import replace

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine import AgentLimits, Finish
from logos_engine.agent import run_agent
from logos_engine.harness import (
    ActionPipeline,
    Budgets,
    HarnessSettings,
    ItemState,
    Workspace,
    work,
)
from logos_engine.harness.clock import StageClock
from logos_engine.harness.loop import LIMIT_GAP, TIME_LIMIT, Repaired
from logos_engine.llm import CallLimiter, LLMConfig, OpenAIClient
from logos_engine.provider import CallDeadline

from .toy_engine import GOOD_REPLIES, STUBBORN_REPLIES, TOY, ToyCtx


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
