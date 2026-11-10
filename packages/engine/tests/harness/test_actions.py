from logos_contract.actions import CATALOGUE, ActionType, PermissionPolicy, Presence

from logos_engine.harness import ActionPipeline, Actor, Checkpoint, InboxKind, Outcome
from logos_engine.harness.actions import MAX_REFUSALS, ToolRefused
from logos_engine.harness.checkpoint import NOT_APPROVED_DEFAULT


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
    select = CATALOGUE["hypothesis.select_set"]
    out = await pipeline_away.submit(select, {}, Actor.agent, _mark(ran))
    assert out is Outcome.queued and ran == []
    assert pipeline_away.inbox()[0].kind is InboxKind.question


async def test_guard_refusal_is_logged_without_running(pipeline):
    ran: list = []
    out = await pipeline.submit(_action("read_compute"), {"rows": True}, Actor.agent, _mark(ran))
    assert out is Outcome.refused and ran == []
    assert pipeline.entries()[-1].reason == "rows never leave"


async def _refused_by_the_tool():
    raise ToolRefused("the step stands")


async def test_a_tool_that_refuses_after_approval_is_logged_as_refused(pipeline, ctx):
    ctx.replies = ["approve"]
    action = CATALOGUE["hypothesis.select_set"]
    out = await pipeline.submit(action, {}, Actor.agent, _refused_by_the_tool)
    entry = pipeline.entries()[-1]
    assert out is Outcome.refused and entry.outcome is Outcome.refused
    assert entry.reason == "the step stands" and entry.chosen == "approve"
    assert entry.answered_by == "researcher"
    assert entry.affected == []


async def test_a_tool_refusal_adds_no_review_item(pipeline_milestones):
    action = _action("content_judgment")
    out = await pipeline_milestones.submit(action, {}, Actor.agent, _refused_by_the_tool)
    assert out is Outcome.refused
    assert pipeline_milestones.inbox() == []
    # positive control: the same call that runs does add the item
    await pipeline_milestones.submit(action, {}, Actor.agent, _noop)
    assert pipeline_milestones.inbox()[-1].kind is InboxKind.review_batch


async def test_do_then_review_runs_and_adds_a_review_item(pipeline_milestones):
    out = await pipeline_milestones.submit(_action("content_judgment"), {}, Actor.agent, _noop)
    assert out is Outcome.done
    assert pipeline_milestones.inbox()[-1].kind is InboxKind.review_batch


async def test_present_must_ask_runs_only_on_approval(pipeline, ctx):
    ran: list = []
    ctx.replies = ["approve", "reject"]
    action = CATALOGUE["hypothesis.select_set"]
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.done
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.refused
    assert ran == [1] and len(ctx.asked) == 2


async def test_a_typed_refusal_keeps_the_words_for_the_agent_and_the_log(pipeline, ctx):
    ctx.replies = ["other"]
    ctx.texts = ["Drop the last covariate"]
    action = CATALOGUE["hypothesis.select_set"]
    assert await pipeline.submit(action, {}, Actor.agent, _noop) is Outcome.refused
    entry = pipeline.entries()[-1]
    assert entry.typed == "Drop the last covariate"
    assert '"Drop the last covariate"' in entry.reason and "call again" in entry.reason


async def test_a_refused_action_is_asked_again_a_bounded_number_of_times(pipeline, ctx):
    ctx.replies = ["reject"] * 5
    action = CATALOGUE["hypothesis.select_set"]
    outcomes = [await pipeline.submit(action, {}, Actor.agent, _noop) for _ in range(5)]
    assert outcomes == [Outcome.refused] * 5
    assert len(ctx.asked) == MAX_REFUSALS + 1
    assert "not asked again" in pipeline.entries()[-1].reason


async def test_an_approval_after_a_revision_runs_the_action(pipeline, ctx):
    ctx.replies = ["reject", "approve"]
    ran: list = []
    action = CATALOGUE["hypothesis.select_set"]
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.refused
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.done
    assert ran == [1]


async def test_user_actor_is_not_asked(pipeline, ctx):
    ran: list = []
    select = CATALOGUE["hypothesis.select_set"]
    out = await pipeline.submit(select, {}, Actor.user, _mark(ran))
    assert out is Outcome.done and ran == [1] and ctx.asked == []


async def test_user_actor_still_meets_guards(pipeline):
    out = await pipeline.submit(_action("read_compute"), {"rows": 1}, Actor.user, _noop)
    assert out is Outcome.refused


async def test_every_path_logs_rechecks_and_emits_with_the_engine_prefix(pipeline_milestones, ctx):
    rechecks: list = []
    pipeline_milestones._recheck = lambda: rechecks.append(1)
    await pipeline_milestones.submit(_action("content_judgment"), {}, Actor.agent, _noop)
    await pipeline_milestones.submit(_action("read_compute"), {"rows": 1}, Actor.agent, _noop)
    assert len(pipeline_milestones.entries()) == 2 and len(rechecks) == 2
    kinds = [kind for kind, _ in ctx.emitted]
    assert kinds.count("toy.action") == 2 and kinds.count("toy.inbox_item") == 1
    entry = pipeline_milestones.entries()[0]
    assert entry.level == "do_then_review" and entry.actor is Actor.agent
    assert len(entry.args_digest) == 16 and entry.policy_version


async def test_the_decision_log_says_why_an_override_below_the_floor_was_not_used(ctx, ws):
    from logos_contract.actions import PermissionPolicy

    from logos_engine.harness import ActionPipeline

    policy = PermissionPolicy(
        presets={"toy": "autopilot"}, overrides={"toy.object_drafting": "auto"}
    )
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    await pipeline.submit(_action("object_drafting"), {}, Actor.agent, _noop)
    entry = pipeline.entries()[0]
    assert entry.level == "do_then_review" and entry.outcome is Outcome.done
    assert "below its floor do_then_review" in entry.reason


async def test_the_question_shows_the_call_in_the_words_the_tool_gives(
    pipeline, pipeline_away, ctx
):
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["approve"]
    words = "these three hypotheses, the first one primary"
    await pipeline.submit(action, {"ids": [1, 2, 3]}, Actor.agent, _noop, text=words)
    await pipeline_away.submit(action, {"ids": [1, 2, 3]}, Actor.agent, _noop, text=words)
    assert words in str(ctx.asked[-1]) and "ids" not in str(ctx.asked[-1])
    assert pipeline_away.inbox()[0].question == f"Allow {words}?"


_CHECK = Checkpoint(
    decides="Pick the hypotheses to carry forward.",
    why="Later stages test only the hypotheses you pick.",
    if_approved="The run goes on with this choice.",
    risk="A weak choice wastes the later stages.",
)


def _checked(ctx, ws, presence):
    policy = PermissionPolicy(presets={"toy": "co_work"}, presence=presence)
    action = CATALOGUE["hypothesis.select_set"]
    return ActionPipeline(
        ctx, ws, policy, "toy", [], lambda: None, checkpoints={action.name: _CHECK}
    )


async def test_a_question_with_a_checkpoint_leads_with_the_decision(ctx, ws):
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["approve"]
    pipeline = _checked(ctx, ws, Presence.present)
    args = {"ids": ["h1", "h2"], "primary": "h1", "note": None, "object_ref": "x"}
    await pipeline.submit(action, args, Actor.agent, _noop)
    question = ctx.asked[-1]
    lines = question.split("\n")
    assert lines == [
        f"Decision: {_CHECK.decides}",
        "The data shows: ids: h1, h2; primary: h1",
        f"Suggested: Approve if you accept what is shown above. {_CHECK.if_approved}",
        f"If you choose otherwise: {NOT_APPROVED_DEFAULT}",
        f"Why it matters: {_CHECK.why}",
        f"Risk: {_CHECK.risk}",
    ]
    assert action.name not in question and "{" not in question and "None" not in question


async def test_the_text_of_a_call_is_the_content_line_of_a_checkpoint(ctx, ws):
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["approve"]
    pipeline = _checked(ctx, ws, Presence.present)
    await pipeline.submit(action, {"ids": [1]}, Actor.agent, _noop, text="these two, in order")
    assert ctx.asked[-1].split("\n")[1] == "The data shows: these two, in order"


async def test_the_inbox_item_of_a_checkpoint_has_the_same_words(ctx, ws):
    action = CATALOGUE["hypothesis.select_set"]
    pipeline = _checked(ctx, ws, Presence.away)
    await pipeline.submit(action, {"ids": ["h1"]}, Actor.agent, _noop)
    question = pipeline.inbox()[0].question
    assert question.startswith(f"Decision: {_CHECK.decides}") and "ids: h1" in question
    assert "Risk: " in question and action.name not in question and "{" not in question


async def test_an_action_without_a_checkpoint_keeps_the_old_words(ctx, ws):
    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["approve"]
    pipeline = ActionPipeline(
        ctx,
        ws,
        PermissionPolicy(presets={"toy": "co_work"}),
        "toy",
        [],
        lambda: None,
        checkpoints={"toy.other": _CHECK},
    )
    await pipeline.submit(action, {"ids": [1]}, Actor.agent, _noop)
    assert ctx.asked[-1] == 'Allow hypothesis.select_set {"ids": [1]}?'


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


async def test_an_action_runs_knowing_who_answered_for_it(pipeline, ctx):
    from logos_engine.harness import answered_by

    seen: list[str] = []

    async def run():
        seen.append(answered_by())

    action = CATALOGUE["hypothesis.select_set"]
    ctx.replies = ["approve"]
    await pipeline.submit(action, {}, Actor.agent, run)
    await pipeline.submit(action, {}, Actor.user, run)
    assert seen == ["researcher", "researcher"] and answered_by() == "agent"
