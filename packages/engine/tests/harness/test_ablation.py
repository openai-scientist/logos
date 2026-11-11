"""The two ablation switches: the independent review and the repair tasks. Each switched-off
stage is a plain toy run; the integrity rules (the permission policy, the hand-off built from
code) hold with both off."""

import asyncio
from dataclasses import replace

from logos_engine.harness import (
    Actor,
    HarnessSettings,
    ItemState,
    Workspace,
    no_fix,
    to_engine_spec,
    work,
)
from logos_engine.testing import EngineHarness, FakeLLMFactory
from logos_engine.testing.backoff import Backoff

from .test_loop import _pipeline
from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    SELECT_SET,
    TOY,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ToyCtx,
    published,
    review_complete,
)

OFF = "review not completed: the independent review was switched off for this run"


def _factory(replies) -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": replies})


async def _run(spec, tmp_path, replies, settings, mode="light"):
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(replies), settings=settings
    ) as h:
        run = await h.create(mode=mode)
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        return published(h), review_complete(h), h.platform.of_type("toy.review")


def test_both_switches_default_to_on():
    settings = to_engine_spec(TOY).parse_settings({})
    assert (settings.review_enabled, settings.repair_enabled) == (True, True)


async def test_review_on_repairs_the_finding_and_is_complete(tmp_path):
    (gaps, body), complete, events = await _run(TOY_WITH_REVIEW, tmp_path, GOOD_REPLIES, {})
    assert (gaps, body, complete) == ([], {"greeting": "Hello again"}, True)
    assert len(events) == 2


async def test_review_off_runs_no_review_and_says_so_in_the_gaps(tmp_path):
    (gaps, body), complete, events = await _run(
        TOY_WITH_REVIEW, tmp_path, GOOD_REPLIES, {"review_enabled": False}
    )
    assert gaps == [OFF] and complete is False
    assert body == {"greeting": "Hello world"} and events == []


async def test_review_off_is_recorded_in_review_json(tmp_path):
    async with EngineHarness(
        to_engine_spec(TOY_WITH_REVIEW),
        tmp_path,
        client_factory=_factory(GOOD_REPLIES),
        settings={"review_enabled": False},
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
    [review] = [p for p in tmp_path.rglob("review.json")]
    assert "switched off" in review.read_text(encoding="utf-8")


async def test_review_off_tells_the_researcher_before_a_pinned_question(tmp_path):
    spec = replace(
        TOY_WITH_PINNED,
        reviewers=TOY_WITH_REVIEW.reviewers,
        review_object="greeting",
        fix=no_fix,
        reviewed_actions={SELECT_SET.name: "greeting"},
    )
    async with EngineHarness(
        to_engine_spec(spec),
        tmp_path,
        client_factory=_factory(PINNED_REPLIES),
        settings={"review_enabled": False},
    ) as h:
        run = await h.create(mode="light")
        pause = Backoff()
        async with asyncio.timeout(5):
            while not (gate := (await h.state(run))["open_gate"]):
                await pause()
        assert "switched off" in gate["prompt"] and "no confirmed problem" not in gate["prompt"]
        assert h.platform.of_type("toy.review") == []


async def test_repair_off_gives_no_repair_task_and_the_item_stays_a_gap(tmp_path):
    (gaps, body), _, _ = await _run(TOY, tmp_path, GOOD_REPLIES, {"repair_enabled": False})
    assert gaps == ["greeting: greeting is missing"] and body == {"greeting": ""}


async def test_repair_off_leaves_the_loop_without_a_model_call():
    ctx = ToyCtx(GOOD_REPLIES)
    ctx.settings = HarnessSettings(repair_enabled=False)
    ws = Workspace(ctx)
    status = await work(ctx, TOY, ws, _pipeline(ctx, ws))
    assert status["greeting"].state is ItemState.red and ws.get("greeting") is None


def _hello_world(ctx, ws) -> None:
    ws.put("greeting", {"text": "Hello world"}, Actor.code)


async def test_repair_off_keeps_a_blocking_finding_as_a_known_risk(tmp_path):
    spec = replace(TOY_WITH_REVIEW, prelude=[_hello_world], tools=[])
    for settings, gaps, text in [
        ({}, [], "Hello again"),
        (
            {"repair_enabled": False},
            ["known risk at greeting.text: a reader sees no sign the greeting was chosen"],
            "Hello world",
        ),
    ]:
        (found, body), _, _ = await _run(spec, tmp_path / str(len(gaps)), GOOD_REPLIES, settings)
        assert (found, body) == (gaps, {"greeting": text})


async def test_integrity_holds_with_both_off(tmp_path):
    # the hand-off still comes from code and the pinned action still queues for the away researcher
    (gaps, body), complete, events = await _run(
        replace(
            TOY_WITH_PINNED,
            reviewers=TOY_WITH_REVIEW.reviewers,
            review_object="greeting",
            fix=no_fix,
        ),
        tmp_path,
        PINNED_REPLIES,
        {"review_enabled": False, "repair_enabled": False},
        mode="auto",
    )
    assert OFF in gaps and "greeting: greeting is missing" in gaps
    assert body == {"greeting": ""} and complete is False and events == []
