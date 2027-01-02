"""The two ablation switches: the independent review and the repair tasks. Each switched-off
stage is a plain toy run; the integrity rules (the permission policy, the hand-off built from
code) hold with both off."""

from dataclasses import replace

from logos_engine.harness import (
    no_fix,
    to_engine_spec,
)
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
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
