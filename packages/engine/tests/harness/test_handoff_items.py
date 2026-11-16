"""A stage that names its hand-off: a run that ends without it says so in its gaps and its signal
ledger, and a revision of that run goes on from the workspace it left with the note of the
send-back in its repair task."""

from dataclasses import replace

import pytest

from logos_engine import SpecError
from logos_engine.harness import Actor, Workspace, to_engine_spec
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .toy_engine import GIVE_UP_REPLIES, GOOD_REPLIES, TOY, published

PLAN = ("plan.json", "toy.plan/v1")
NOTE = "the next stage needs the plan: write a greeting that starts with Hello"


def _plan(ws: Workspace) -> dict | None:
    """The object the next stage needs: made only when the greeting is met."""
    greeting = ws.get("greeting")
    if greeting is None or not greeting["text"].startswith("Hello"):
        return None
    return {"greeting": greeting["text"]}


def _toy(preludes: list[str], *, declared: bool = True):
    def prelude(ctx, ws: Workspace) -> None:
        preludes.append("ran")
        ws.put("asked", {"answer": "given once"}, Actor.code)

    spec = replace(TOY, prelude=[prelude], outputs=[(*PLAN, _plan)])
    return replace(spec, handoff_items={PLAN[0]: "greeting"}) if declared else spec


def _gap_signals(h) -> list[dict]:
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    return [s for s in meta.metadata["signals"] if s["refs"]["object"] == "next_stage_input"]


async def _run(h, **kwargs) -> str:
    run = await h.create(mode="light", **kwargs)
    await h.wait_phase(run, "published")
    await h.wait_delivered(run)
    return run


def _revision(prior: str, note: str = NOTE) -> dict:
    feedback = [{"source_stage_key": "toy", "note": note}]
    return {"inputs": {"prior_engine_run_id": prior, "revision": True, "feedback": feedback}}


async def test_a_run_without_its_hand_off_says_why_in_its_gaps_and_signals(tmp_path):
    factory = FakeLLMFactory(tool_replies={"stage": GIVE_UP_REPLIES})
    async with EngineHarness(to_engine_spec(_toy([])), tmp_path, client_factory=factory) as h:
        await _run(h)
        gaps, _ = published(h)
        assert gaps[0].startswith("no hand-off: toy.plan/v1 was not made")
        assert "Greeting is not met" in gaps[0]
        (signal,) = _gap_signals(h)
        assert signal["kind"] == "stage_gap" and signal["status"] == "open"
        assert signal["detail"].startswith("toy.plan/v1 was not made. Greeting is not met:")


async def test_a_run_that_makes_its_hand_off_carries_no_such_gap(tmp_path):
    # positive control: the same stage with the item met
    factory = FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})
    async with EngineHarness(to_engine_spec(_toy([])), tmp_path, client_factory=factory) as h:
        await _run(h)
        assert published(h)[0] == [] and _gap_signals(h) == []


async def test_without_a_declared_hand_off_the_stage_is_as_before(tmp_path):
    factory = FakeLLMFactory(tool_replies={"stage": GIVE_UP_REPLIES})
    spec = to_engine_spec(_toy([], declared=False))
    assert spec.revise_entry is None
    async with EngineHarness(spec, tmp_path, client_factory=factory) as h:
        await _run(h)
        assert not any(g.startswith("no hand-off") for g in published(h)[0])
        assert _gap_signals(h) == []


async def test_a_revision_goes_on_from_the_workspace_with_the_note(tmp_path):
    preludes: list[str] = []
    spec = to_engine_spec(_toy(preludes))
    assert spec.revise_entry == "work"
    factory = FakeLLMFactory(tool_replies={"stage": GIVE_UP_REPLIES})
    async with EngineHarness(spec, tmp_path, client_factory=factory) as h:
        first = await _run(h, stage_run_id="sr-1")
        factory.tool_replies["stage"] = GOOD_REPLIES
        h.platform.artifacts.clear()
        await _run(h, stage_run_id="sr-2", **_revision(first))
        assert preludes == ["ran"]  # the prelude, and what it asked, are not done again
        task = factory.clients[-1].messages[0][-1]["content"]
        assert "This stage was sent back" in task and NOTE in task
        gaps, _ = published(h)
        assert gaps == [] and _gap_signals(h) == []
        assert any(m.filename == PLAN[0] for m, _ in h.platform.artifacts.values())


async def test_a_revision_of_a_run_that_handed_off_starts_from_the_beginning(tmp_path):
    # control: only a run that ended without its hand-off is resumed
    preludes: list[str] = []
    factory = FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})
    async with EngineHarness(to_engine_spec(_toy(preludes)), tmp_path, client_factory=factory) as h:
        first = await _run(h, stage_run_id="sr-1")
        await _run(h, stage_run_id="sr-2", **_revision(first, "say it more warmly"))
        assert preludes == ["ran", "ran"]


def test_a_hand_off_item_must_name_an_output_and_an_item():
    with pytest.raises(SpecError, match="unknown output"):
        to_engine_spec(replace(_toy([]), handoff_items={"nothing.json": "greeting"}))
    with pytest.raises(SpecError, match="unknown item"):
        to_engine_spec(replace(_toy([]), handoff_items={PLAN[0]: "nothing"}))
