"""A tool of the agent that needs the researcher's answer in its own call puts its question
through the question queue: it is checked before the gate, it waits its turn at the gate, and the
work that reads what it feeds waits while it is open."""

import asyncio
from dataclasses import replace

import pytest

from logos_engine.context import Answer, AskOption
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessRule,
    Question,
    QuestionRefused,
    Workspace,
    ask_question,
    bound_workspace,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.questions import Questions, bound_questions

from .toy_engine import GOOD_REPLIES, ToyCtx

OPTIONS = (
    AskOption(id="hours", label="Hours worked (recommended)", description="The outcome is hours."),
    AskOption(id="salary", label="Salary", description="The outcome is the salary."),
)
GOOD = Ask("Outcome", "Which column is the outcome?", OPTIONS, "hours")


class BlockingResearcher(ToyCtx):
    """A scripted researcher at the gate whose context can run a coroutine from a worker thread,
    as a run does; ``answer_when`` holds the gate open for at most ``patience`` seconds."""

    def __init__(self, replies, *, answer_when=None, patience: float = 1.0):
        super().__init__(replies, budget=100_000)
        self._loop = asyncio.get_running_loop()
        self.asked: list[str] = []
        self.headers: list[str] = []
        self.sealed: list[str] = []
        self._answer_when = answer_when
        self._patience = patience

    def ask(self, question, options, recommended, why, **kwargs):
        return self._blocking(self.ask_async(question, options, recommended, why, **kwargs))

    async def ask_async(
        self, question, options, recommended, why, *, counted=True, header="", sealed=False
    ):
        self.asked.append(question)
        if sealed:
            self.sealed.append(question)
        self.headers.append(header)
        waited = 0.0
        while self._answer_when is not None and not self._answer_when() and waited < self._patience:
            await asyncio.sleep(0.01)
            waited += 0.01
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")

    def _blocking(self, call):
        return asyncio.run_coroutine_threadsafe(call, self._loop).result()


def _question(build=lambda ws: GOOD, **kwargs) -> Question:
    def on_answer(ws: Workspace, answer: Answer) -> None:
        ws.put("outcome", {"column": answer.option_id}, Actor.user)

    return Question("tool:outcome", build, on_answer, feeds=("outcome",), **kwargs)


def _queue(ctx, ws) -> Questions:
    return Questions(ctx, ws, (), Journal(ctx, HarnessState(), persist=False))


def _spans(ctx):
    return [e for e in ctx.events if e["type"] == "toy.span" and e["kind"] == "question"]


async def test_a_question_a_tool_puts_is_asked_and_its_answer_is_written_by_code():
    ctx = BlockingResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    answer = await _queue(ctx, ws).ask_for(_question())
    assert answer.option_id == "hours" and ws.get("outcome") == {"column": "hours"}
    assert ctx.asked == [GOOD.text] and ctx.headers == ["Outcome"]
    (span,) = _spans(ctx)
    assert span["result"] == "accepted" and span["name"] == "tool:outcome"


@pytest.mark.parametrize(
    "broken",
    [
        replace(GOOD, options=()),
        replace(GOOD, header="Which outcome column"),
        replace(GOOD, recommended="salary"),
        replace(GOOD, options=(OPTIONS[0], AskOption(id="x", label="X"))),
    ],
    ids=["no options", "label too long", "suggestion not first", "option says nothing"],
)
async def test_a_broken_question_of_a_tool_is_never_asked_and_the_tool_hears_why(broken):
    ctx = BlockingResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    with pytest.raises(QuestionRefused) as refused:
        await _queue(ctx, ws).ask_for(_question(lambda ws: broken))
    assert refused.value.problems and ctx.asked == [] and ws.get("outcome") is None
    assert [s["result"] for s in _spans(ctx)] == ["rejected"]


async def test_a_question_of_a_tool_that_cannot_be_built_yet_is_not_asked():
    ctx = BlockingResearcher(GOOD_REPLIES)
    with pytest.raises(QuestionRefused):
        await _queue(ctx, Workspace(ctx)).ask_for(_question(lambda ws: None))
    assert ctx.asked == []


async def test_a_rule_of_the_tool_is_checked_like_the_frame():
    ctx = BlockingResearcher(GOOD_REPLIES)
    no_hours = HarnessRule(
        "Hours is never offered.",
        lambda ask: "hours is offered" if any(o.id == "hours" for o in ask.options) else None,
        "Offer another column.",
    )
    with pytest.raises(QuestionRefused, match="hours is offered"):
        await _queue(ctx, Workspace(ctx)).ask_for(_question(rules=(no_hours,)))
    assert ctx.asked == []


async def test_a_tool_on_a_worker_thread_asks_through_the_queue_of_the_step():
    ctx = BlockingResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    queue = _queue(ctx, ws)
    with bound_workspace(ws), bound_questions(queue):
        answer = await asyncio.to_thread(ask_question, ctx, _question())
    assert answer.option_id == "hours" and ws.get("outcome") == {"column": "hours"}


async def test_without_a_queue_a_question_passes_the_same_checks():
    ctx = BlockingResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    with bound_workspace(ws):
        with pytest.raises(QuestionRefused):
            long_label = _question(lambda ws: replace(GOOD, header="Which outcome column"))
            await asyncio.to_thread(ask_question, ctx, long_label)
        assert ctx.asked == []
        answer = await asyncio.to_thread(ask_question, ctx, _question())
    assert answer.option_id == "hours"


async def test_the_readers_of_what_a_question_feeds_wait_while_it_is_open_and_not_after():
    ctx = BlockingResearcher(GOOD_REPLIES, answer_when=lambda: False, patience=0.2)
    ws = Workspace(ctx)
    queue = _queue(ctx, ws)
    asking = asyncio.ensure_future(queue.ask_for(_question()))
    await asyncio.sleep(0.05)
    assert queue.held() == {"outcome"}  # open at the gate: its readers wait
    await asking
    assert queue.held() == set()


async def test_two_questions_of_tools_take_the_gate_one_after_the_other():
    ctx = BlockingResearcher(GOOD_REPLIES, answer_when=lambda: False, patience=0.1)
    ws = Workspace(ctx)
    queue = _queue(ctx, ws)
    first, second = _question(), replace(_question(), key="tool:second")
    await asyncio.gather(queue.ask_for(first), queue.ask_for(second))
    # the second text is only asked once the first answer is in: the spans do not overlap
    assert [s["name"] for s in _spans(ctx)] == ["tool:outcome", "tool:second"]


SEALED = replace(GOOD, recommended="salary", sealed=True)


async def test_a_sealed_question_keeps_its_suggestion_to_itself_and_needs_no_option_first():
    ctx = BlockingResearcher(GOOD_REPLIES)
    ws = Workspace(ctx)
    answer = await _queue(ctx, ws).ask_for(_question(lambda ws: SEALED))
    assert ctx.sealed == [GOOD.text] and answer.option_id == "salary"
    # the stand-in answer is still one of the options, sealed or not
    stranger = replace(SEALED, recommended="wages")
    with pytest.raises(QuestionRefused, match="wages"):
        await _queue(ctx, ws).ask_for(_question(lambda ws: stranger))


class SyncResearcher:
    """A run context that has only the sync ask of a step run on a worker thread."""

    def __init__(self):
        self.calls: list[dict] = []

    def ask(self, question, options, recommended, why, **kwargs):
        self.calls.append({"question": question, "recommended": recommended, **kwargs})
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")


def test_without_a_queue_the_checked_question_goes_to_the_sync_ask_of_the_run():
    ctx = SyncResearcher()
    ws = Workspace(ToyCtx([]))
    with bound_workspace(ws):
        answer = ask_question(ctx, _question(lambda ws: SEALED))
        assert answer.option_id == "salary" and ws.get("outcome") == {"column": "salary"}
        assert ctx.calls[0]["sealed"] is True and ctx.calls[0]["header"] == "Outcome"
        assert ctx.calls[0]["counted"] is False
        with pytest.raises(QuestionRefused):
            ask_question(ctx, _question(lambda ws: replace(GOOD, options=())))
    assert len(ctx.calls) == 1
