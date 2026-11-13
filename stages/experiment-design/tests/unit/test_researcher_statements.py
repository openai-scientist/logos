"""A statement of the researcher is recorded only after a researcher's answer to one question: the
tool puts that question itself and the pipeline adds no second one."""

import inspect
from typing import Any

from logos_contract.actions import Level, PermissionPolicy, Presence, Preset
from logos_engine.context import Answer
from logos_engine.harness import ActionPipeline, Actor, Outcome, effective_level

from logos_experiment_design.tools import ACTIONS, design_tools
from logos_experiment_design.tools.comparison import ASK_COMPARISON
from logos_experiment_design.tools.prior import KEY
from logos_experiment_design.tools.timing import CONFIRM_TIMING
from tests.support import world

PRIOR = "experiment_design.record_prior_knowledge"


class _Ctx:
    engine_key = "experiment_design"

    def __init__(self, reply: str):
        self.reply = reply
        self.asked: list[str] = []

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        pass

    async def ask_async(self, question: str, options, recommended: str, why: str, **_: Any):
        self.asked.append(question)
        return Answer(option_id=self.reply, label=self.reply, text="", by="researcher")


def _pipeline(ctx: _Ctx, ws) -> ActionPipeline:
    policy = PermissionPolicy(
        presets={"experiment_design": Preset.milestones}, presence=Presence.present
    )
    return ActionPipeline(ctx, ws, policy, "experiment_design", [], lambda: None)  # type: ignore[arg-type]


def test_the_tool_that_writes_as_the_researcher_puts_the_question_itself_and_asks_once(fresh):
    policy = PermissionPolicy(
        presets={"experiment_design": Preset.milestones}, presence=Presence.present
    )
    found = {ht.action for ht in design_tools() if "Actor.user" in inspect.getsource(ht.tool.run)}
    assert found == {
        PRIOR,
        CONFIRM_TIMING.name,
        ASK_COMPARISON.name,
        "experiment_design.record_premortem",
        "experiment_design.record_student_forecasts",
    }
    # the pipeline asks nothing for it, because the tool's own question is the one that records
    # the reply; a rule of the pipeline here would put the same question twice
    assert effective_level(ACTIONS[PRIOR], policy, "experiment_design") is Level.auto
    # the tool puts its question itself, once, and the reply it records is the researcher's
    ctx, ws = fresh
    ctx.reply = ("researcher", "approve", "")
    assert world.call(ctx, ws, "record_prior_knowledge")["ok"] is True
    assert len(ctx.asked) == 1 and "already looked at this dataset" in ctx.asked[0]
    assert ws.get("prior_knowledge") is not None


async def test_the_student_sees_one_question_and_the_reply_is_the_researchers(fresh):
    ctx, ws = fresh
    pipeline_asked = _Ctx("reject")
    ctx.reply = ("researcher", "approve", "")

    async def run() -> None:
        world.call(ctx, ws, "record_prior_knowledge")

    outcome = await _pipeline(pipeline_asked, ws).submit(ACTIONS[PRIOR], {}, Actor.agent, run)

    assert outcome is Outcome.done and pipeline_asked.asked == [] and len(ctx.asked) == 1
    assert ws.get(KEY)["status"] == "none_seen"


async def test_an_unanswered_question_leaves_no_statement_of_the_researcher(fresh):
    """The positive control of the one above: the same path with nobody answering."""
    ctx, ws = fresh
    ctx.reply = ("agent", "approve", "I saw everything")

    async def run() -> None:
        world.call(ctx, ws, "record_prior_knowledge")

    outcome = await _pipeline(_Ctx("reject"), ws).submit(ACTIONS[PRIOR], {}, Actor.agent, run)

    assert outcome is Outcome.done and len(ctx.asked) == 1
    assert ws.get(KEY) == {
        "status": "not_recorded",
        "text": "",
        "reason": "no researcher answered the question",
    }
    assert not ws.take_user_put(KEY)


async def test_drafting_is_not_asked_before_it_runs(fresh):
    """The positive control: the same pipeline asks nothing for an action that only drafts."""
    ctx, ws = fresh
    asking = _Ctx("reject")
    ran: list[int] = []

    async def run() -> None:
        ran.append(1)

    outcome = await _pipeline(asking, ws).submit(
        ACTIONS["experiment_design.set_program"], {}, Actor.agent, run
    )

    assert outcome is Outcome.done and ran == [1] and asking.asked == []
