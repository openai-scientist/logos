"""A sealed question of a tool keeps its suggestion to itself, and its stand-in answer is still one
of the options."""

from dataclasses import replace

import pytest

from logos_engine.context import Answer, AskOption, OptionFact
from logos_engine.harness import (
    Actor,
    Ask,
    Question,
    QuestionRefused,
    Workspace,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.questions import Questions
from logos_engine.testing.gate import answered

from .toy_engine import GOOD_REPLIES, ToyCtx

OPTIONS = (
    AskOption(id="hours", label="Hours worked (recommended)", description="The outcome is hours."),
    AskOption(id="salary", label="Salary", description="The outcome is the salary."),
)
GOOD = Ask("Outcome", "Which column is the outcome?", OPTIONS, "hours")


class SealedResearcher(ToyCtx):
    """A scripted researcher at the gate that notes which questions were asked sealed."""

    def __init__(self, replies):
        super().__init__(replies, budget=100_000)
        self.sealed: list[str] = []

    async def ask_async(
        self,
        question,
        options,
        recommended,
        why,
        *,
        counted=True,
        header="",
        sealed=False,
        action="",
    ):
        if sealed:
            self.sealed.append(question)
        return answered(self, option_id=recommended, label=recommended, text="", by="researcher")


def _question(build=lambda ws: GOOD, **kwargs) -> Question:
    def on_answer(ws: Workspace, answer: Answer) -> None:
        ws.put("outcome", {"column": answer.option_id}, Actor.user)

    return Question("tool:outcome", build, on_answer, feeds=("outcome",), **kwargs)


def _queue(ctx, ws) -> Questions:
    return Questions(ctx, ws, (), Journal(ctx, HarnessState(), persist=False))


SEALED = replace(GOOD, recommended="salary", sealed=True)


async def test_a_sealed_question_keeps_its_suggestion_to_itself_and_needs_no_option_first():
    ctx = SealedResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    answer = await _queue(ctx, ws).ask_for(_question(lambda ws: SEALED))
    assert ctx.sealed == [GOOD.text] and answer.option_id == "salary"
    # the stand-in answer is still one of the options, sealed or not
    stranger = replace(SEALED, recommended="wages")
    with pytest.raises(QuestionRefused, match="wages"):
        await _queue(ctx, ws).ask_for(_question(lambda ws: stranger))


FACT = OptionFact(name="rows", value=346, unit="rows")
SOURCED = FACT.model_copy(update={"ref": "c"})


@pytest.mark.parametrize(
    ("hours", "asked"),
    [
        (OPTIONS[0].model_copy(update={"facts": [FACT]}), False),  # facts with no source
        (OPTIONS[0].model_copy(update={"facts": [FACT], "source_refs": ["column:hours"]}), True),
        (OPTIONS[0].model_copy(update={"facts": [SOURCED]}), True),
        # one of two facts has no source, and the option names none
        (OPTIONS[0].model_copy(update={"facts": [SOURCED, FACT]}), False),
    ],
)
async def test_an_option_with_facts_is_asked_only_with_a_source(hours, asked):
    ctx = SealedResearcher(GOOD_REPLIES)
    question = _question(lambda ws: replace(GOOD, options=(hours, OPTIONS[1])))
    try:
        answer = await _queue(ctx, Workspace(ctx)).ask_for(question)
    except QuestionRefused:
        answer = None
    assert (answer is not None) is asked
