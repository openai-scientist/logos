"""Questions are scheduled work: the researcher answers, code writes the answer, an answered
question is not asked again, and a call that needs approval runs only once it is approved."""

import asyncio
from dataclasses import replace
from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.context import Answer, AskOption
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Ask,
    HarnessTool,
    ItemState,
    Outcome,
    Question,
    Workspace,
)
from logos_engine.harness import work as run_work
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.testing.gate import answered

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    SELECT_SET,
    TOY,
    TOY_WITH_PINNED,
    ToyCtx,
    select_set_tool,
)

OPTIONS = (
    AskOption(id="hours", label="Hours worked (recommended)", description="The outcome is hours."),
    AskOption(id="salary", label="Salary", description="The outcome is the salary."),
)
GOOD = Ask("Outcome", "Which column is the outcome?", OPTIONS, "hours")


class Researcher(ToyCtx):
    """A scripted researcher at the gate: ``answer_when`` holds the gate open until it is true
    (at most ``patience`` seconds), as a person thinks before answering."""

    def __init__(self, replies, *, answer_when=None, patience: float = 2.0, **kwargs: Any):
        super().__init__(replies, budget=100_000, **kwargs)
        self.asked: list[str] = []
        self.headers: list[str] = []
        self.model_calls_when_asked: list[int] = []
        self.ready_when_answered: list[bool] = []
        self._answer_when = answer_when
        self._patience = patience

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        header: str = "",
        action: str = "",
    ) -> Answer:
        self.asked.append(question)
        self.headers.append(header)
        self.model_calls_when_asked.append(self.llm_calls)
        if self._answer_when is not None:
            waited = 0.0
            while not self._answer_when() and waited < self._patience:
                await asyncio.sleep(0.01)
                waited += 0.01
            self.ready_when_answered.append(bool(self._answer_when()))
        return answered(self, option_id=recommended, label=recommended, text="", by="researcher")


def _pipeline(ctx, ws, preset=Preset.milestones):
    policy = PermissionPolicy(presets={"toy": preset}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


def _outcome_question(build=lambda ws: GOOD, **kwargs: Any) -> Question:
    def on_answer(ws: Workspace, answer: Answer) -> None:
        ws.put("outcome", {"column": answer.option_id}, Actor.user)

    return Question("outcome", build, on_answer, feeds=("outcome",), **kwargs)


async def _work(ctx, spec, journal=None):
    ws = Workspace(ctx, journal)
    status = await run_work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    return ws, status


def _spans(ctx, kind: str) -> list[dict[str, Any]]:
    return [e for e in ctx.events if e["type"] == "toy.span" and e["kind"] == kind]


async def test_a_well_formed_question_reaches_the_gate_and_its_answer_is_written_by_code():
    ctx = Researcher(GOOD_REPLIES)  # the control of the broken questions above
    spec = replace(TOY, questions=[_outcome_question()])
    ws, _ = await _work(ctx, spec)
    assert ctx.asked == [GOOD.text] and ctx.headers == ["Outcome"]
    assert ws.get("outcome") == {"column": "hours"}
    (asked,) = _spans(ctx, "question")
    assert asked["result"] == "accepted" and asked["ms"] >= 0


async def test_an_answered_question_is_not_asked_again_on_a_rerun():
    ctx = Researcher(GOOD_REPLIES)
    spec = replace(TOY, questions=[_outcome_question()])
    journal = Journal(ctx, HarnessState(), persist=False)
    await _work(ctx, spec, journal)
    assert journal.state.answered["outcome"]["option"] == "hours"
    again = Researcher(GOOD_REPLIES)
    state = journal.state.model_copy(deep=True)
    ws, _ = await _work(again, spec, Journal(again, state, persist=False))
    assert again.asked == []


# -- a call that needs approval waits for it without holding the agent ---------------------------


async def test_a_call_answered_later_runs_as_it_was_made_once_the_researcher_approves():
    for later in (True, False):
        ctx = Researcher(PINNED_REPLIES)
        tools = [
            *TOY.tools,
            HarnessTool(
                select_set_tool, SELECT_SET.name, writes=("selection",), answer_later=later
            ),
        ]
        spec = replace(TOY_WITH_PINNED, tools=tools)
        ws = Workspace(ctx, Journal(ctx, HarnessState(), persist=False))
        pipeline = _pipeline(ctx, ws)
        status = await run_work(ctx, spec, ws, pipeline)
        assert status["greeting"].state is ItemState.green
        assert ws.get("selection") == {"ids": ["a"]}  # the approved call ran with its arguments
        assert len(ctx.asked) == 1
        if later:
            # the agent ended its task before the researcher was asked
            assert ctx.model_calls_when_asked == [2]
            selects = [e for e in pipeline.entries() if e.action == SELECT_SET.name]
            assert [e.outcome for e in selects] == [Outcome.queued, Outcome.done]
            assert selects[-1].answered_by == "researcher" and selects[-1].chosen == "approve"
            assert [i for i in pipeline.inbox() if i.kind.value == "question"] == []
        else:  # the control: the agent waited inside its turn
            assert ctx.model_calls_when_asked == [1]


async def test_a_call_answered_later_that_the_researcher_refuses_does_not_run():
    class Refuser(Researcher):
        async def ask_async(self, question, options, recommended, why, **kwargs):
            await super().ask_async(question, options, recommended, why, **kwargs)
            return Answer(option_id="reject", label="Reject", text="not a", by="researcher")

    ctx = Refuser(PINNED_REPLIES)
    tool = HarnessTool(select_set_tool, SELECT_SET.name, answer_later=True)
    spec = replace(TOY_WITH_PINNED, tools=[*TOY.tools, tool])
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    await run_work(ctx, spec, ws, pipeline)
    assert ws.get("selection") is None
    last = [e for e in pipeline.entries() if e.action == SELECT_SET.name][-1]
    assert last.outcome is Outcome.refused and last.typed == "not a"


class _Paused(BaseException):
    """A stop of the step in the middle of a tool, as a pause cancels it."""


async def test_a_stop_while_an_approved_call_runs_leaves_its_question_to_be_answered_again():
    stops = [True]

    def select_once_stopped(ctx: Any, args: Any) -> dict[str, Any]:
        if stops and stops.pop():
            raise _Paused
        return select_set_tool.run(ctx, args)

    tool = HarnessTool(
        replace(select_set_tool, run=select_once_stopped),
        SELECT_SET.name,
        writes=("selection",),
        answer_later=True,
    )
    spec = replace(TOY_WITH_PINNED, tools=[*TOY.tools, tool])
    ctx = Researcher(PINNED_REPLIES)
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    with pytest.raises(_Paused):
        await run_work(ctx, spec, ws, _pipeline_with(ctx, ws, journal), journal)
    assert ws.get("selection") is None
    again = Researcher(PINNED_REPLIES)
    resumed = Journal(again, journal.state.model_copy(deep=True), persist=False)
    ws = Workspace(again, resumed)
    pipeline = _pipeline_with(again, ws, resumed)
    await run_work(again, spec, ws, pipeline, resumed)
    # the approval was not lost: the question was put again and the approved call ran
    assert len(again.asked) == 1
    assert ws.get("selection") == {"ids": ["a"]}
    assert [i for i in pipeline.inbox() if i.kind.value == "question"] == []


def _pipeline_with(ctx, ws, journal):
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)
