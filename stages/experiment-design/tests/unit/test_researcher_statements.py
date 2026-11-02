"""An action that records the researcher's own words is asked before it runs, at every preset a
light run uses: a review that comes after would record a statement the researcher never made."""

import inspect
from typing import Any

from logos_contract.actions import CATALOGUE, Level, PermissionPolicy, Presence, Preset
from logos_engine.context import Answer
from logos_engine.harness import ActionPipeline, Actor, Outcome, effective_level

from logos_experiment_design.tools import ACTIONS, design_tools
from logos_experiment_design.tools.prior import KEY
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


def test_the_tools_that_write_as_the_researcher_are_found_and_all_ask_under_milestones():
    policy = PermissionPolicy(
        presets={"experiment_design": Preset.milestones}, presence=Presence.present
    )
    found = {ht.action for ht in design_tools() if "Actor.user" in inspect.getsource(ht.tool.run)}
    assert found == {PRIOR}
    for name in found:
        action = ACTIONS.get(name) or CATALOGUE[name]
        assert effective_level(action, policy, "experiment_design") is Level.must_ask, name


async def test_a_rejected_question_records_no_prior_knowledge(fresh):
    ctx, ws = fresh
    asking = _Ctx("reject")
    ran: list[int] = []

    async def run() -> None:
        ran.append(1)
        world.call(ctx, ws, "record_prior_knowledge")

    outcome = await _pipeline(asking, ws).submit(ACTIONS[PRIOR], {}, Actor.agent, run)

    assert outcome is Outcome.refused and ran == [] and len(asking.asked) == 1
    assert ws.get(KEY) is None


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
