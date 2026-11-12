"""The review that runs before the pipeline asks about a pinned action: the findings join the
question, one version is reviewed once, and a stage without the field behaves as before."""

import asyncio
from dataclasses import replace

import pytest
from logos_contract.actions import CATALOGUE, ActionType, PermissionPolicy, Presence, Preset
from logos_contract.base import Severity

from logos_engine import SpecError, StageCapReached
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Checkpoint,
    HarnessFinding,
    Reviewer,
    Verification,
    no_fix,
    to_engine_spec,
)
from logos_engine.harness.review import review_before, reviewed_record
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff

from .toy_engine import (
    PINNED_REPLIES,
    SELECT_SET,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ScriptedLLM,
    _verify,
    published,
)

SCENARIO = "a reader sees no sign the greeting was chosen"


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


async def test_the_review_event_comes_before_the_question_and_the_finding_is_in_it(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log)), tmp_path, client_factory=Shared(PINNED_REPLIES)
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert log == ["review"]  # the reviewer ran before the question was put
        await h.platform.wait_for(lambda: bool(h.platform.of_type("toy.review")))
        [event] = h.platform.of_type("toy.review")
        assert event.payload["object"] == "greeting" and event.payload["blocking"] == 1
        assert SCENARIO in gate["prompt"] and "stay known risks" in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, _ = published(h)
    # the final review step skipped the version the question already covered
    assert log == ["review"]
    assert gaps == [f"known risk at greeting.text: {SCENARIO}"]


async def test_a_stage_without_the_field_asks_as_before_and_reviews_at_the_end(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log, reviewed=False)),
        tmp_path,
        client_factory=Shared(PINNED_REPLIES),
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert log == [] and SCENARIO not in gate["prompt"]
        assert 'toy.select_set {"ids": ["a"]}' in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
    assert log == ["review"]  # only the final step reviewed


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


async def test_a_stage_cap_in_the_review_is_a_gap_and_the_question_still_goes_out(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log, raises=StageCapReached("the stage token cap"))),
        tmp_path,
        client_factory=Shared(PINNED_REPLIES),
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert "did not finish: the stage token cap" in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, _ = published(h)
    assert gaps == ["review not completed: the stage token cap"]


async def test_a_researcher_who_is_away_gets_the_finding_in_the_queued_question(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log)), tmp_path, client_factory=Shared(PINNED_REPLIES)
    ) as h:
        run_id = await h.create(mode="auto")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, _ = published(h)
        [item] = [e.payload for e in h.platform.of_type("toy.inbox_item")]
    # the run ends on the queue path; the finding is in the queued question and stays a known risk
    assert SCENARIO in item["question"]
    assert gaps == ["ready_to_select_set", f"known risk at greeting.text: {SCENARIO}"]
    assert log == ["review"]


# -- review_before on its own --------------------------------------------------------------------


def _finding(anchor="plan.steps", **changes) -> HarnessFinding:
    values = {
        "category": "logic",
        "severity": Severity.blocking,
        "anchor": anchor,
        "evidence": f"quote of {anchor}",
        "failure_scenario": f"{anchor} is wrong",
        "fix": f"repair {anchor}",
    }
    return HarnessFinding(**{**values, **changes})


def _reviewer(log: list, *findings: HarnessFinding) -> Reviewer:
    async def review(ctx, obj):
        log.append(obj)
        return list(findings)

    return Reviewer("r", frozenset({"logic"}), review, _verify)


async def test_one_version_is_reviewed_once_and_asked_about_twice_with_the_same_words(ctx, ws):
    log: list = []
    reviewers = [_reviewer(log, _finding())]
    ws.put("plan", {"steps": [1], "title": "t"}, Actor.agent)
    first = await review_before(ctx, "plan", ws, reviewers, 2)
    second = await review_before(ctx, "plan", ws, reviewers, 2)
    assert first == second and "plan.steps is wrong" in first
    assert len(log) == 1 and reviewed_record(ws, "plan")["rounds"] == 1


async def test_a_new_version_gets_a_scoped_round_and_keeps_only_findings_on_changed_fields(ctx, ws):
    log: list = []
    reviewers = [_reviewer(log, _finding("plan.steps"), _finding("plan.title"))]
    ws.put("plan", {"steps": [1], "title": "t"}, Actor.agent)
    await review_before(ctx, "plan", ws, reviewers, 2)
    ws.put("plan", {"steps": [1, 2], "title": "t"}, Actor.agent)
    words = await review_before(ctx, "plan", ws, reviewers, 2)
    assert len(log) == 2
    assert "plan.steps is wrong" in words and "plan.title is wrong" not in words
    assert reviewed_record(ws, "plan")["rounds"] == 2
    [risk_a, risk_b] = reviewed_record(ws, "plan")["known_risks"]
    assert {risk_a["anchor"], risk_b["anchor"]} == {"plan.steps", "plan.title"}


async def test_a_version_after_the_last_round_is_not_re_reviewed(ctx, ws):
    log: list = []
    reviewers = [_reviewer(log, _finding())]
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, reviewers, 1)
    ws.put("plan", {"steps": [1, 2]}, Actor.agent)
    words = await review_before(ctx, "plan", ws, reviewers, 1)
    assert "not re-reviewed" in words and len(log) == 1
    record = reviewed_record(ws, "plan")
    assert record["skipped"] and record["stopped"]  # the final step skips it and names the gap


async def test_an_object_that_does_not_exist_yet_has_no_review(ctx, ws):
    log: list = []
    assert await review_before(ctx, "plan", ws, [_reviewer(log, _finding())], 2) == ""
    assert log == []


async def test_a_clean_review_says_so(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    words = await review_before(ctx, "plan", ws, [_reviewer([])], 2)
    assert words == "An independent review found no confirmed problem."


async def test_an_unconfirmed_finding_is_not_shown(ctx, ws):
    async def plausible(ctx, finding):
        return Verification.plausible

    reviewer = replace(_reviewer([], _finding()), verify=plausible)
    ws.put("plan", {"steps": [1]}, Actor.agent)
    words = await review_before(ctx, "plan", ws, [reviewer], 2)
    assert "plan.steps" not in words and reviewed_record(ws, "plan")["known_risks"] == []


# -- the pipeline hook ---------------------------------------------------------------------------


def _pipeline(ctx, ws, preset, presence, hook, checkpoints=None) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": preset}, presence=presence)
    return ActionPipeline(
        ctx,
        ws,
        policy,
        "toy",
        [],
        lambda: None,
        None,
        checkpoints,
        hook,  # type: ignore[arg-type]
    )


async def _noop():
    return None


@pytest.mark.parametrize("checkpointed", [True, False])
async def test_the_notes_join_the_question_with_and_without_a_checkpoint(ctx, ws, checkpointed):
    seen: list[str] = []

    async def hook(action):
        seen.append(action.name)
        return "NOTE: a problem"

    words = {"toy.select_set": Checkpoint("Pick it", "why", "yes", "no")} if checkpointed else {}
    pipe = _pipeline(ctx, ws, Preset.autopilot, Presence.present, hook, words)
    await pipe.submit(SELECT_SET, {"ids": ["a"]}, Actor.agent, _noop)
    assert seen == ["toy.select_set"] and "NOTE: a problem" in ctx.asked[0]


async def test_the_hook_does_not_run_when_nothing_is_asked(ctx, ws):
    async def hook(action):
        raise AssertionError("no question is put")

    auto = ActionType(name="toy.read", group="read_compute")
    pipe = _pipeline(ctx, ws, Preset.autopilot, Presence.present, hook)
    await pipe.submit(auto, {}, Actor.agent, _noop)  # auto level: no question
    await pipe.submit(SELECT_SET, {}, Actor.user, _noop)  # the user is the one asking
    assert ctx.asked == []


def test_reviewed_actions_need_reviewers_and_a_declared_action():
    with pytest.raises(SpecError, match="need reviewers"):
        to_engine_spec(replace(TOY_WITH_PINNED, reviewed_actions={SELECT_SET.name: "greeting"}))
    with pytest.raises(SpecError, match="not declared"):
        to_engine_spec(replace(TOY_WITH_REVIEW, reviewed_actions={"toy.nothing": "greeting"}))
    assert "hypothesis.select_set" in CATALOGUE


async def test_findings_are_followed_by_the_sentence_that_asks_the_researcher_to_check_them(
    ctx, ws
):
    from logos_engine.harness.review import CHECK_THE_FINDINGS

    ws.put("plan", {"steps": [1]}, Actor.agent)
    words = await review_before(ctx, "plan", ws, [_reviewer([], _finding())], 2)
    assert words.splitlines()[-1] == CHECK_THE_FINDINGS
    ws.put("clean", {"steps": [1]}, Actor.agent)
    assert CHECK_THE_FINDINGS not in await review_before(ctx, "clean", ws, [_reviewer([])], 2)
