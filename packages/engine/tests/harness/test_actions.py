from logos_contract.actions import CATALOGUE, ActionType

from logos_engine.context import Answer
from logos_engine.harness import Actor, InboxKind, Outcome


def _action(group: str) -> ActionType:
    return ActionType(name=f"toy.{group}", group=group)


def _mark(ran: list):
    async def run():
        ran.append(1)

    return run


async def _noop():
    return None


class _Counting:
    calls = 0

    async def __call__(self):
        self.calls += 1


def _answer(option_id: str) -> Answer:
    return Answer(option_id=option_id, label=option_id, text="", by="researcher")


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


async def test_do_then_review_runs_and_adds_a_review_item(pipeline_milestones):
    out = await pipeline_milestones.submit(_action("content_judgment"), {}, Actor.agent, _noop)
    assert out is Outcome.done
    assert pipeline_milestones.inbox()[-1].kind is InboxKind.review_batch


async def test_overturn_marks_entry_and_never_reruns(pipeline_milestones):
    counting = _Counting()
    await pipeline_milestones.submit(_action("content_judgment"), {}, Actor.agent, counting)
    pipeline_milestones.overturn(0, _answer("reject"))
    assert pipeline_milestones.entries()[0].overturned and counting.calls == 1


async def test_present_must_ask_runs_only_on_approval(pipeline, ctx):
    ran: list = []
    ctx.replies = ["approve", "reject"]
    action = CATALOGUE["hypothesis.select_set"]
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.done
    assert await pipeline.submit(action, {}, Actor.agent, _mark(ran)) is Outcome.refused
    assert ran == [1] and len(ctx.asked) == 2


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
