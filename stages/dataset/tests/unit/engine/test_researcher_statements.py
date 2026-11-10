"""An action that records a statement as the researcher's own is asked before it runs, at every
preset a light run uses: a review that comes after would record a false statement."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from logos_contract.actions import CATALOGUE, ActionType, Level, PermissionPolicy, Presence, Preset
from logos_engine.context import Answer
from logos_engine.harness import ActionPipeline, Actor, Outcome, effective_level

from logos_dataset.tools import ACTIONS, dataset_tools
from logos_dataset.workspace import dictionary_of, survey_design
from tests.support import call, prepared

SPEAKS_FOR_THE_RESEARCHER = {
    "dataset.answer_word",
    "dataset.confirm_key_meaning",
    "dataset.confirm_rule",
    "dataset.confirm_source_attributes",
    "dataset.confirm_sensitive",
    "dataset.set_survey_design",
    "dataset.set_provenance",
}


class _Ctx:
    engine_key = "dataset"

    def __init__(self, reply: str):
        self.reply = reply
        self.asked: list[str] = []

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        pass

    async def ask_async(self, question: str, options, recommended: str, why: str, **_: Any):
        self.asked.append(question)
        return Answer(option_id=self.reply, label=self.reply, text="", by="researcher")


def _pipeline(ctx: _Ctx, ws) -> ActionPipeline:
    policy = PermissionPolicy(presets={"dataset": Preset.milestones}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "dataset", [], lambda: None)  # type: ignore[arg-type]


def _action(name: str) -> ActionType:
    return ACTIONS.get(name) or CATALOGUE[name]


def test_the_tools_that_write_as_the_researcher_are_found_and_all_ask_under_milestones():
    policy = PermissionPolicy(presets={"dataset": Preset.milestones}, presence=Presence.present)
    found = {ht.action for ht in dataset_tools() if "Actor.user" in inspect.getsource(ht.tool.run)}
    assert found == SPEAKS_FOR_THE_RESEARCHER
    for name in found:
        assert effective_level(_action(name), policy, "dataset") is Level.must_ask, name


@pytest.mark.parametrize(
    ("tool", "args", "name"),
    [
        ("confirm_key_meaning", {"column": "ResponseId"}, "dataset.confirm_key_meaning"),
        ("confirm_source_attributes", {}, "dataset.confirm_source_attributes"),
        ("set_survey_design", {"column": "Pay", "role": "weight"}, "dataset.set_survey_design"),
    ],
)
async def test_a_rejected_question_leaves_the_statement_unconfirmed(tmp_path, tool, args, name):
    ctx, ws = prepared(tmp_path)
    call(ctx, ws, "set_source_attributes", **_ATTRIBUTES)
    asking = _Ctx("reject")
    ran: list[int] = []

    async def run() -> None:
        ran.append(1)
        call(ctx, ws, tool, **args)

    outcome = await _pipeline(asking, ws).submit(_action(name), args, Actor.agent, run)

    assert outcome is Outcome.refused and ran == [] and len(asking.asked) == 1
    assert not any(r.get("key_confirmed") for r in dictionary_of(ws))
    assert not (ws.get("source_attributes") or {}).get("confirmed")
    assert survey_design(ws) == {}


async def test_an_approved_question_runs_the_confirmation(tmp_path):
    ctx, ws = prepared(tmp_path)
    asking = _Ctx("approve")

    async def run() -> None:
        call(ctx, ws, "confirm_key_meaning", column="ResponseId")

    action = _action("dataset.confirm_key_meaning")
    outcome = await _pipeline(asking, ws).submit(action, {}, Actor.agent, run)

    assert outcome is Outcome.done and len(asking.asked) == 1
    assert next(r for r in dictionary_of(ws) if r["column"] == "ResponseId")["key_confirmed"]


async def test_drafting_is_not_asked_before_it_runs(tmp_path):
    """The positive control: the same pipeline asks nothing for an action that only drafts."""
    ctx, ws = prepared(tmp_path)
    asking = _Ctx("reject")
    ran: list[int] = []

    async def run() -> None:
        ran.append(1)

    outcome = await _pipeline(asking, ws).submit(
        _action("dataset.map_question"), {}, Actor.agent, run
    )

    assert outcome is Outcome.done and ran == [1] and asking.asked == []


_ATTRIBUTES: dict[str, Any] = {
    "measurement": "self_report",
    "design": "cross_section",
    "sampling": "self_selected",
    "larger_set": "all Stack Overflow users in 2025",
    "represents": "unknown",
    "source": "model",
}
