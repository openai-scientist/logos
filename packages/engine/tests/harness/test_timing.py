"""The timing of a stage: the span every timed piece of work emits, and the reader that gives the
first question, the waits after answers, the active time and the seconds nothing explains."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import ActionPipeline, Workspace, work
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.spec import to_engine_spec
from logos_engine.harness.timing import emit_span, span, summarize
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .test_outcomes import ALONE, UnitArgs, _ctx, _nothing, tool_reply
from .toy_engine import TOY, TOY_SPEC_PRELUDE_ONLY, ScriptedLLM, ToyCtx

START = datetime(2026, 11, 10, 12, 0, 0, tzinfo=UTC)


def _at(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _event(type_: str, at: float, cls: str = "activity", **payload: Any) -> dict[str, Any]:
    return {"type": type_, "class": cls, "ts": _at(at), "payload": payload}


def _gate_open(at: float, gate: str) -> dict[str, Any]:
    return _event("run.gate_opened", at, "platform", gate_id=gate)


def _gate_close(at: float, gate: str) -> dict[str, Any]:
    return _event("run.gate_closed", at, "platform", gate_id=gate)


def test_a_run_without_events_has_no_timing():
    timing = summarize([])
    assert timing.first_question_s is None and timing.waits == [] and timing.active_s == 0


def test_the_first_question_is_the_first_gate_counted_from_the_first_event():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(40, "g1"),
        _gate_close(45, "g1"),
        _gate_open(90, "g2"),
    ]
    assert summarize(events).first_question_s == 40


def test_a_run_that_asks_nothing_has_no_first_question():
    assert summarize([_event("x.item", 0), _event("x.item", 30)]).first_question_s is None


def test_a_wait_runs_from_an_answer_to_the_next_gate_or_to_the_end():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(20, "g1"),
        _gate_close(24, "g1"),
        _gate_open(60, "g2"),
        _gate_close(61, "g2"),
        _event("run.published", 75, "platform"),
    ]
    waits = [(w.gate_id, w.wait_s, w.until) for w in summarize(events).waits]
    assert waits == [("g1", 36, "question"), ("g2", 14, "end")]


def test_an_open_gate_with_no_work_is_not_the_time_of_the_stage():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(10, "g1"),
        _gate_close(70, "g1"),
        _event("run.published", 80, "platform"),
    ]
    timing = summarize(events)
    assert (timing.wall_s, timing.gate_idle_s, timing.active_s) == (80, 60, 20)


def test_work_that_runs_while_a_gate_is_open_stays_in_the_active_time():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(10, "g1"),
        _event("x.agent.tool", 50, ms=30_000),  # ran from 20 to 50, inside the open gate
        _gate_close(70, "g1"),
        _event("run.published", 80, "platform"),
    ]
    timing = summarize(events)
    assert timing.gate_idle_s == 30 and timing.active_s == 50


def test_a_gate_still_open_at_the_end_counts_as_idle():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(10, "g1"),
        _event("x.item", 40),
    ]
    timing = summarize(events)
    assert timing.gate_idle_s == 30 and timing.active_s == 10


def test_blind_seconds_are_the_active_seconds_no_work_explains():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _event("x.settle", 10, ms=10_000),  # 0 to 10
        _event("x.agent.turn", 40, model_ms=20_000, tools_ms=5_000),  # 15 to 40
        _event("x.progress", 50, seconds=8, state="done", task="reading"),  # 42 to 50
        _event("x.progress", 20, seconds=10, state="running", task="reading"),  # not work
    ]
    timing = summarize(events)
    assert timing.active_s == 50 and timing.blind_s == 7  # 10 to 15 and 40 to 42


def test_overlapping_work_counts_once_in_blind_time_and_each_in_its_kind():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _event("x.span", 20, kind="derive", name="a", ms=20_000),
        _event("x.span", 20, kind="call", name="b", ms=20_000),
    ]
    timing = summarize(events)
    assert timing.blind_s == 0 and timing.spans == 2
    assert timing.by_kind == {"derive": {"s": 20.0, "count": 1}, "call": {"s": 20.0, "count": 1}}


def test_an_event_from_before_spans_counts_under_the_kind_of_its_type():
    events = [
        _event("x.agent.tool", 5, ms=2_000),
        _event("x.agent.call", 9, ms=3_000),
        _event("x.settle", 12, ms=1_000),
        _event("x.agent.turn", 20, model_ms=4_000, tools_ms=2_000),
        _event("x.review", 30, ms=5_000),
    ]
    assert {k: v["s"] for k, v in summarize(events).by_kind.items()} == {
        "tool": 2,
        "call": 3,
        "derive": 1,
        "model": 6,
        "review": 5,
    }


def test_a_platform_event_is_never_work_even_with_milliseconds():
    assert summarize([_event("run.cost", 5, "platform", ms=4_000)]).by_kind == {}


def test_one_stage_of_a_run_that_spans_several_starts_at_its_own_first_event():
    def of(stage: str, event: dict[str, Any]) -> dict[str, Any]:
        return {**event, "stage_key": stage}

    events = [
        of("dataset", _event("run.step_changed", 0, "lifecycle")),
        of("dataset", _gate_open(30, "g1")),
        of("hypothesis", _event("run.step_changed", 100, "lifecycle")),
        of("hypothesis", _gate_open(112, "g2")),
    ]
    assert summarize(events, "dataset").first_question_s == 30
    assert summarize(events, "hypothesis").first_question_s == 12
    assert summarize(events, "execution").first_question_s is None  # no such stage
    assert summarize(events).first_question_s == 30


def test_the_stage_ends_when_it_completes_not_when_the_researcher_accepts_it():
    events = [
        _event("run.step_changed", 0, "lifecycle"),
        _event("x.span", 10, kind="call", name="a", ms=10_000),
        _event("stage.status_changed", 10, "platform", status="COMPLETED"),
        _event("stage.status_changed", 16, "platform", status="ACCEPTED"),
    ]
    timing = summarize(events)
    assert timing.wall_s == 10 and timing.blind_s == 0


def test_events_come_in_any_order():
    events = [
        _gate_close(24, "g1"),
        _event("run.step_changed", 0, "lifecycle"),
        _gate_open(20, "g1"),
    ]
    assert summarize(events).first_question_s == 20


# -- the span an engine emits ------------------------------------------------------------------


def test_a_span_carries_what_ran_how_long_and_how_it_ended():
    ctx = ToyCtx([])
    ident = emit_span(ctx, "derive", "screening", 1500, item="quality", result="stale")
    (event,) = ctx.events
    assert event == {
        "type": "toy.span",
        "id": ident,
        "parent": None,
        "kind": "derive",
        "name": "screening",
        "item": "quality",
        "ms": 1500,
        "queued_ms": 0,
        "result": "stale",
    }


def test_a_span_block_times_its_body_and_marks_an_error():
    ctx = ToyCtx([])
    with span(ctx, "call", "ok"):
        pass
    with pytest.raises(ValueError), span(ctx, "call", "bad"):
        raise ValueError("boom")
    results = [(e["name"], e["result"], e["ms"] >= 0) for e in ctx.events]
    assert results == [("ok", "accepted", True), ("bad", "error", True)]


def test_a_context_with_no_engine_emits_no_span_and_does_not_fail():
    class Bare:
        pass

    emit_span(Bare(), "call", "x", 5)


def test_a_span_is_a_work_interval_the_reader_counts():
    ctx = ToyCtx([])
    emit_span(ctx, "prelude", "reading", 12_000)
    event = ctx.events[0]
    row = {"type": event["type"], "class": "activity", "ts": _at(12), "payload": event}
    timing = summarize([_event("run.step_changed", 0, "lifecycle"), row])
    assert timing.by_kind == {"prelude": {"s": 12.0, "count": 1}} and timing.blind_s == 0


# -- what the loop emits -----------------------------------------------------------------------


async def test_every_prelude_step_leaves_a_span_named_by_its_function():
    ctx = ToyCtx([])
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.autopilot}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, None)
    await work(
        ctx, TOY_SPEC_PRELUDE_ONLY, ws, pipeline, Journal(ctx, HarnessState(), persist=False)
    )
    spans = [e for e in ctx.events if e["type"] == "toy.span"]
    assert [(s["kind"], s["name"], s["result"]) for s in spans if s["kind"] == "prelude"] == [
        ("prelude", "_hello_from_code", "accepted")
    ]


async def test_every_check_of_the_contract_leaves_a_span():
    """The check of the contract between two pieces of work is the stage's time too."""
    ctx = ToyCtx([])
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.autopilot}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, None)
    await work(
        ctx, TOY_SPEC_PRELUDE_ONLY, ws, pipeline, Journal(ctx, HarnessState(), persist=False)
    )
    spans = [e for e in ctx.events if e["type"] == "toy.span" and e["kind"] == "check"]
    assert spans and {s["name"] for s in spans} == {"contract"}


@pytest.mark.parametrize("fails", [False, True])
async def test_a_call_by_code_leaves_a_span_for_its_item(fails):
    a, b = ALONE.contract
    unit = "m"

    def by_code(ws: Workspace):
        return "set_b", UnitArgs(unit=unit)

    spec = replace(ALONE, contract=[a, replace(b, by_code=by_code)], prelude=[_nothing])
    replies = [tool_reply(("set_a", {"unit": "m"})), tool_reply(("finish", {"note": "a done"}))]
    ctx = _ctx(ScriptedLLM(replies), item_max_attempts=1)
    if fails:  # a tool that raises: the item stays red, the span says rejected
        spec = replace(
            spec,
            tools=[
                *spec.tools[:1],
                replace(spec.tools[1], tool=replace(spec.tools[1].tool, run=_raises)),
            ],
        )
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.autopilot}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, None)
    await work(ctx, spec, ws, pipeline, Journal(ctx, HarnessState(), persist=False))
    coded = [e for e in ctx.events if e["type"] == "toy.span" and e["kind"] == "by_code"]
    assert coded and {(e["name"], e["item"]) for e in coded} == {("set_b", "b")}
    assert {e["result"] for e in coded} == ({"rejected"} if fails else {"accepted"})


def _raises(ctx: Any, args: Any) -> Any:
    raise RuntimeError("the call failed")


def test_a_stage_declares_its_span_event():
    assert f"{TOY.engine_key}.span" in to_engine_spec(TOY).activity_types


async def test_the_start_of_a_stage_leaves_a_span_before_its_first_work(tmp_path):
    """The seconds from the start of the run to its first step (the inputs fetched and checked) are
    the stage's time too: they come first among the spans of the run."""
    async with EngineHarness(
        to_engine_spec(TOY_SPEC_PRELUDE_ONLY), tmp_path, client_factory=FakeLLMFactory()
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        spans = [e.payload for e in h.platform.of_type("toy.span")]
    assert [(s["kind"], s["name"]) for s in spans[:2]] == [
        ("start", "stage_start"),
        ("prelude", "_hello_from_code"),
    ]
    assert [s["name"] for s in spans].count("stage_start") == 1
