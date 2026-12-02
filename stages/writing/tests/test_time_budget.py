"""The minutes the stage may work on a run: past them nothing is repaired or done again, and the
run says so."""

from types import SimpleNamespace

from logos_engine.testing.fake_llm import tool_reply
from logos_engine.testing.probe import ProbeCtx
from pydantic import BaseModel

import logos_writing.clock as clock
import logos_writing.steps.common as common
from logos_writing.settings import WritingSettings
from logos_writing.steps.common import minutes_worked, out_of_time, time_gap


def _ctx(limit: int, run: str, waited: float = 0.0):
    return SimpleNamespace(
        request=SimpleNamespace(stage_run_id=run),
        settings=SimpleNamespace(writing_budget_minutes=limit),
        gate_wait_s=waited,
    )


def test_the_stage_has_ninety_minutes_unless_its_settings_say_otherwise():
    assert WritingSettings().writing_budget_minutes == 90
    assert WritingSettings(writing_budget_minutes=0).writing_budget_minutes == 0


def test_the_clock_starts_at_the_first_step_and_leaves_out_the_waits_at_gates(monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(clock.time, "monotonic", lambda: now[0])
    ctx = _ctx(90, "run-clock")
    assert minutes_worked(ctx) == 0 and not out_of_time(ctx) and time_gap(ctx) == []
    now[0] += 89 * 60
    assert not out_of_time(ctx)
    now[0] += 60
    assert out_of_time(ctx)
    assert time_gap(ctx) == [
        "time: the stage worked past its 90 minutes; from then on what a check found was "
        "recorded and not repaired"
    ]
    # Twenty minutes of the ninety were the researcher's, at a gate: they are not the stage's.
    ctx.gate_wait_s = 20 * 60
    assert minutes_worked(ctx) == 70 and not out_of_time(ctx)
    # Another run has its own clock.
    assert minutes_worked(_ctx(90, "run-other")) == 0


def test_no_limit_is_never_passed(monkeypatch):
    now = [5.0]
    monkeypatch.setattr(clock.time, "monotonic", lambda: now[0])
    ctx = _ctx(0, "run-free")
    minutes_worked(ctx)
    now[0] += 10_000 * 60
    assert not out_of_time(ctx) and time_gap(ctx) == []


class _Answer(BaseModel):
    text: str = ""


def _asking(monkeypatch, replies, run: str):
    """A context whose model answers from ``replies``, the engine's own call loop behind it."""
    now = [0.0]
    monkeypatch.setattr(clock.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(common, "progress", lambda *a, **k: None)
    monkeypatch.setattr(common, "with_notes", lambda ctx, system, task: (system, task))
    ctx = ProbeCtx("writing", replies)
    ctx.request = SimpleNamespace(stage_run_id=run)
    ctx.settings = SimpleNamespace(writing_budget_minutes=90, repairs=2, call_max_tokens=10_000)
    minutes_worked(ctx)  # the clock starts
    return ctx, now


def _ask(ctx):
    return common.ask(
        ctx,
        "one",
        role="stage",
        system="s",
        task={},
        schema=_Answer,
        check=lambda o, final: [] if o.text == "good" else [f"{o.text!r} is not good"],
    )


def test_within_the_limit_a_rejected_answer_goes_back_to_the_model(monkeypatch):
    replies = [tool_reply(("finish", {"text": "poor"})), tool_reply(("finish", {"text": "good"}))]
    ctx, _ = _asking(monkeypatch, replies, "run-within")
    assert _ask(ctx) == (_Answer(text="good"), [])
    assert len(ctx.llm.sent) == 2


def test_past_the_limit_an_answer_goes_back_once_and_no_more(monkeypatch):
    """v141: the steps that end a run always fall past the limit, and with no repair at all each
    kept the one rule its first wording broke (the abstract, 13 of 21 edits, 8 of 9 revisions the
    researcher asked for). One answer still goes back; the next is kept with what it breaks."""
    replies = [tool_reply(("finish", {"text": "poor"})), tool_reply(("finish", {"text": "good"}))]
    ctx, now = _asking(monkeypatch, replies, "run-past")
    now[0] += 91 * 60
    assert _ask(ctx) == (_Answer(text="good"), [])
    assert len(ctx.llm.sent) == 2
    poor = [tool_reply(("finish", {"text": "poor"})) for _ in range(3)]
    ctx, now = _asking(monkeypatch, poor, "run-past-twice")
    now[0] += 91 * 60
    assert _ask(ctx) == (_Answer(text="poor"), ["'poor' is not good"])
    assert len(ctx.llm.sent) == 2  # the second answer did not go back


def test_past_the_limit_a_call_may_keep_its_first_answer_as_it_is(monkeypatch):
    replies = [tool_reply(("finish", {"text": "poor"})), tool_reply(("finish", {"text": "good"}))]
    ctx, now = _asking(monkeypatch, replies, "run-first")
    now[0] += 91 * 60
    out = common.ask(
        ctx,
        "one",
        role="stage",
        system="s",
        task={},
        schema=_Answer,
        check=lambda o, final: [] if o.text == "good" else [f"{o.text!r} is not good"],
        once_more=False,
    )
    assert out == (_Answer(text="poor"), ["'poor' is not good"])
    assert len(ctx.llm.sent) == 1  # nothing went back to the model


def test_past_the_limit_a_reply_that_submits_no_answer_does_not_end_the_run(monkeypatch):
    """A model that types its answer as text has submitted none: it is asked to submit it, past
    the limit as before it, and the run goes on."""
    typed = tool_reply(content='{"text": "poor"}')
    poor = [tool_reply(("finish", {"text": "poor"})) for _ in range(2)]
    ctx, now = _asking(monkeypatch, [typed, *poor], "run-typed")
    now[0] += 91 * 60
    assert _ask(ctx) == (_Answer(text="poor"), ["'poor' is not good"])
    # The typed reply, the answer that went back once, and the one kept.
    assert len(ctx.llm.sent) == 3
