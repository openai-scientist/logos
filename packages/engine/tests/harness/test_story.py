"""The story builder turns the decision log into decisions and keeps numbers in facts."""

import pytest
from logos_contract.actions import CATALOGUE, PermissionPolicy, Presence, Preset
from logos_contract.artifacts import Validity

from logos_engine.harness import ActionPipeline, Actor, StoryBuilder, Workspace
from logos_engine.harness.journal import HarnessState, Journal

SELECT = CATALOGUE["hypothesis.select_set"]


async def _noop() -> None:
    return None


def _log(ctx):
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ws, ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)


async def test_every_log_line_is_one_decision_and_only_a_researcher_confirms(ctx):
    ctx.replies = ["approve", "other"]
    ctx.texts = ["", "keep one"]
    ws, pipeline = _log(ctx)
    await pipeline.submit(SELECT, {"k": 1}, Actor.agent, _noop)
    await pipeline.submit(SELECT, {"k": 2}, Actor.agent, _noop)
    ctx.replies = []
    ws.decision_entries()[0].answered_by = "agent"  # an auto-mode default is not a researcher
    await pipeline.submit(SELECT, {"k": 3}, Actor.user, _noop)

    story = StoryBuilder("toy", ws).build()

    assert len(story.decisions) == len(ws.decision_entries()) == 3
    assert [d.confirmed for d in story.decisions] == [False, True, True]
    assert story.decisions[1].typed == "keep one" and story.decisions[1].chosen == "other"


def test_a_code_decided_line_is_added_and_never_confirmed(ws):
    builder = StoryBuilder("toy", ws)
    builder.code_decided("toy.code_decided", "adjusted for age", affected=["plan"])
    decision = builder.build().decisions[0]
    assert decision.actor == "code" and decision.confirmed is False


def test_a_fact_comes_back_as_a_mark_and_the_story_is_stable(ws):
    def build() -> bytes:
        b = StoryBuilder("toy", ws)
        rows = b.fact("rows.total", 1204, "card", unit="rows")
        share = b.fact("missing.share", 0.123456, "card", precision=3)
        b.limitation(Validity.external, f"{rows} rows, {share} missing.", "card")
        b.figure("flow", {"n": 1204}, f"Flow of {rows} rows")
        return b.build().model_dump_json().encode()

    assert build() == build()
    assert b'"value":0.123' in build()


def test_a_bare_digit_in_a_built_sentence_is_refused(ws):
    b = StoryBuilder("toy", ws)
    b.fact("rows.total", 1204, "card")
    b.limitation(Validity.external, "Only 1204 rows.", "card")
    with pytest.raises(ValueError, match="digit stands outside a mark"):
        b.build()


def test_a_fact_added_twice_with_other_content_is_refused(ws):
    b = StoryBuilder("toy", ws)
    b.fact("rows.total", 1, "card")
    assert b.fact("rows.total", 1, "card") == "{{rows.total}}"
    with pytest.raises(ValueError, match="twice"):
        b.fact("rows.total", 2, "card")
