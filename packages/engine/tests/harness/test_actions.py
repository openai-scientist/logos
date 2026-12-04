import pytest
from logos_contract.actions import CATALOGUE, ActionType, PermissionPolicy, Presence, Preset

from logos_engine.harness import ActionPipeline, Actor, InboxKind, Outcome
from logos_engine.testing.gate import answered


def _action(group: str) -> ActionType:
    return ActionType(name=f"toy.{group}", group=group)


def _mark(ran: list):
    async def run():
        ran.append(1)

    return run


async def _noop():
    return None


async def test_away_must_ask_queues_and_does_not_run(pipeline_away):
    ran: list = []
    lock = CATALOGUE["experiment_design.lock_plan"]
    out = await pipeline_away.submit(lock, {}, Actor.agent, _mark(ran))
    assert out is Outcome.queued and ran == []
    assert pipeline_away.inbox()[0].kind is InboxKind.question


async def test_guard_refusal_is_logged_without_running(pipeline):
    ran: list = []
    out = await pipeline.submit(_action("read_compute"), {"rows": True}, Actor.agent, _mark(ran))
    assert out is Outcome.refused and ran == []
    assert pipeline.entries()[-1].reason == "rows never leave"


async def test_autopilot_selects_a_set_and_still_queues_the_lock(ctx, ws):
    policy = PermissionPolicy(presets={"toy": Preset.autopilot}, presence=Presence.away)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    selected = []
    selection = await pipeline.submit(
        CATALOGUE["hypothesis.select_set"], {}, Actor.agent, _mark(selected)
    )
    lock = await pipeline.submit(CATALOGUE["experiment_design.lock_plan"], {}, Actor.agent, _noop)
    assert (selection, lock) == (Outcome.done, Outcome.queued)
    assert selected == [1]
    assert [entry.action for entry in pipeline.inbox()] == ["experiment_design.lock_plan"]


async def test_present_must_ask_runs_only_on_approval(pipeline, ctx):
    ran: list = []
    ctx.replies = ["approve", "reject"]
    action = CATALOGUE["hypothesis.select_set"]
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.done
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.refused
    assert ran == [1] and len(ctx.asked) == 2


@pytest.mark.parametrize("asked_now", [False, True], ids=["answered_later", "asked_now"])
@pytest.mark.parametrize(
    ("by", "outcome", "ran"),
    [("agent", Outcome.refused, []), ("researcher", Outcome.done, [1])],
)
async def test_a_pinned_approval_runs_only_when_the_researcher_gave_it(
    pipeline, ctx, asked_now, by, outcome, ran
):
    done: list = []
    lock = CATALOGUE["experiment_design.lock_plan"]
    if asked_now:
        ctx.replies, ctx.by = ["approve"], by
        out = await pipeline.submit(lock, {}, Actor.agent, _mark(done))
    else:
        answer = answered(ctx, option_id="approve", label="Approve", text="", by=by)
        out = await pipeline.submit(lock, {}, Actor.agent, _mark(done), answer=answer)
    assert out is outcome and done == ran


@pytest.mark.parametrize(
    ("text", "words"),
    [
        # approve with words typed beside it: the words are the researcher's, and are kept
        ("keep H2 as well", ["keep H2 as well"]),
        # control: approve with no words adds none
        ("", []),
    ],
)
async def test_words_typed_with_an_approval_are_kept_as_the_researchers(ctx, text, words):
    from logos_contract.actions import PermissionPolicy, Presence, Preset

    from logos_engine.harness import ActionPipeline, Workspace
    from logos_engine.harness.journal import HarnessState, Journal

    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies, ctx.texts = ["approve"], [text]
    assert await pipeline.submit(action, {}, Actor.agent, _noop) is Outcome.done
    assert ws.researcher_words(with_approved=True) == words
    assert ws.researcher_words(action.name, with_approved=True) == words
    assert ws.researcher_words() == []  # control: the default is the words of a refusal only


async def test_user_actor_still_meets_guards(pipeline):
    out = await pipeline.submit(_action("read_compute"), {"rows": 1}, Actor.user, _noop)
    assert out is Outcome.refused


async def test_a_stage_ends_with_a_gap_for_an_action_the_researcher_kept_refusing(pipeline, ctx):
    from logos_engine.harness.journal import HarnessState
    from logos_engine.harness.spec import _gaps

    ctx.replies = ["other", "approve"]
    ctx.texts = ["use a smaller set"]
    action = CATALOGUE["hypothesis.select_set"]
    await pipeline.submit(action, {}, Actor.agent, _noop)
    assert _gaps(HarnessState(entries=pipeline.entries())) == [
        "select set: the researcher did not approve it, so it did not happen. "
        'Their words: "use a smaller set"'
    ]
    await pipeline.submit(action, {}, Actor.agent, _noop)
    assert _gaps(HarnessState(entries=pipeline.entries())) == []


@pytest.mark.parametrize(
    ("asked", "listed"),
    [
        # a request made in the words of the reject: the gate asked again lists it with its state
        (["add a rival H2 about selection"], True),
        # control: no request, no list
        ([], False),
    ],
)
async def test_a_pinned_gate_asked_again_lists_the_requests_with_their_state(
    pipeline, ctx, ws, asked, listed
):
    from logos_engine.harness import requests

    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["other", "reject"]
    ctx.texts = ["add a rival H2 about selection"]
    await pipeline.submit(action, {}, Actor.agent, _noop)
    requests.add(ws, asked, "hypothesis")
    await pipeline.submit(action, {}, Actor.agent, _noop)
    shown = ctx.asked[-1]
    assert (requests.LABEL in shown) is listed
    assert ("add a rival H2 about selection: still open" in shown.replace('"', "")) is listed
    assert (requests.LABEL in ctx.asked[0]) is False


async def test_a_proposal_refused_three_times_is_not_asked_again_but_a_changed_one_is(
    pipeline, ctx
):
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["reject"] * 3 + ["approve"]
    for _ in range(3):
        await pipeline.submit(action, {"ids": ["h1"]}, Actor.agent, _noop)
    assert await pipeline.submit(action, {"ids": ["h1"]}, Actor.agent, _noop) is Outcome.refused
    assert len(ctx.asked) == 3  # the fourth time the same proposal is refused without asking
    assert await pipeline.submit(action, {"ids": ["h2"]}, Actor.agent, _noop) is Outcome.done
    assert len(ctx.asked) == 4
