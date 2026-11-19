"""A review that cannot answer before a pinned action is a gap; the question still goes out."""

import asyncio
from dataclasses import replace

from logos_engine.harness import (
    Reviewer,
    no_fix,
    to_engine_spec,
)
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff

from .toy_engine import (
    PINNED_REPLIES,
    SELECT_SET,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ScriptedLLM,
    published,
)


class Shared(ScriptedLLM):
    def __call__(self, role, config, usage, settings=None):
        return self


def _counting(log: list[str], raises: Exception | None = None) -> Reviewer:
    wording = TOY_WITH_REVIEW.reviewers[0]

    async def review(ctx, obj):
        log.append("review")
        if raises is not None:
            raise raises
        return await wording.review(ctx, obj)

    return replace(wording, review=review)


def _spec(log: list[str], *, reviewed: bool = True, raises: Exception | None = None):
    return replace(
        TOY_WITH_PINNED,
        reviewers=[_counting(log, raises)],
        review_object="greeting",
        fix=no_fix,
        reviewed_actions={SELECT_SET.name: "greeting"} if reviewed else {},
    )


async def _gate(h, run_id):
    pause = Backoff()
    async with asyncio.timeout(5):
        while not (gate := (await h.state(run_id))["open_gate"]):
            await pause()
    return gate


async def test_a_reviewer_that_fails_is_a_gap_and_the_question_still_goes_out(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log, raises=RuntimeError("model down"))),
        tmp_path,
        client_factory=Shared(PINNED_REPLIES),
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert "The review by wording gave no answer: RuntimeError: model down" in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, body = published(h)
    assert gaps == ["review by wording not done: RuntimeError: model down"]
    assert body == {"greeting": "Hello world"} and log == ["review"]
