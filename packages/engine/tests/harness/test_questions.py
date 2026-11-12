"""Questions are scheduled work: code checks a question before the researcher sees it, the work
that does not read its answer goes on while the gate is open, a rewrite in plainer words is never
waited for, and a call that needs approval can wait for its answer without holding the agent."""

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
    CheckResult,
    ContractItem,
    HarnessSettings,
    HarnessTool,
    ItemState,
    Outcome,
    Question,
    Workspace,
    current_workspace,
)
from logos_engine.harness import work as run_work
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.questions import problems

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
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")


def _pipeline(ctx, ws, preset=Preset.milestones):
    policy = PermissionPolicy(presets={"toy": preset}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


def _outcome_question(build=lambda ws: GOOD, **kwargs: Any) -> Question:
    def on_answer(ws: Workspace, answer: Answer) -> None:
        ws.put("outcome", {"column": answer.option_id}, Actor.user)

    return Question("outcome", build, on_answer, feeds=("outcome",), **kwargs)


def _outcome_item() -> ContractItem:
    def check(ws: Workspace) -> CheckResult:
        return CheckResult(ws.get("outcome") is not None, "no outcome is chosen")

    return ContractItem("outcome", "outcome.column", check)


async def _work(ctx, spec, journal=None):
    ws = Workspace(ctx, journal)
    status = await run_work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    return ws, status


def _spans(ctx, kind: str) -> list[dict[str, Any]]:
    return [e for e in ctx.events if e["type"] == "toy.span" and e["kind"] == kind]


# -- the frame is checked before the gate ---------------------------------------------------------


def _with(**changes: Any) -> Ask:
    return replace(GOOD, **changes)


BROKEN = {
    "no column to choose from": _with(options=()),
    "five options": _with(
        options=tuple(
            AskOption(id=f"c{i}", label=f"Column {i}", description="A column.") for i in range(5)
        ),
        recommended="c0",
    ),
    "a label too long": _with(header="Which outcome column"),
    "the suggestion not first": _with(recommended="salary"),
    "an option that says nothing": _with(options=(OPTIONS[0], AskOption(id="x", label="X"))),
}


def test_the_frame_accepts_a_well_formed_question():
    assert problems(GOOD) == []


@pytest.mark.parametrize("broken", list(BROKEN.values()), ids=list(BROKEN))
async def test_a_broken_question_never_reaches_the_gate(broken):
    ctx = Researcher(GOOD_REPLIES)
    spec = replace(TOY, questions=[_outcome_question(lambda ws: broken)])
    ws, _ = await _work(ctx, spec)
    assert ctx.asked == [] and ws.get("outcome") is None
    (refused,) = _spans(ctx, "question")
    assert refused["result"] == "rejected" and refused["name"] == "outcome"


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


async def test_a_question_rule_of_the_stage_is_checked_like_the_frame():
    from logos_engine.harness import HarnessRule

    no_salary = HarnessRule(
        "Salary is never offered as an outcome.",
        lambda ask: "salary is offered" if any(o.id == "salary" for o in ask.options) else None,
        "Offer another column.",
    )
    ctx = Researcher(GOOD_REPLIES)
    await _work(ctx, replace(TOY, questions=[_outcome_question(rules=(no_salary,))]))
    assert ctx.asked == []


# -- the gate is open while other work runs ------------------------------------------------------


async def test_while_the_gate_is_open_the_work_that_does_not_read_the_answer_runs_to_its_end():
    spec = replace(TOY, contract=[*TOY.contract, _outcome_item()], questions=[_outcome_question()])
    for concurrency, overlapped in ((2, True), (1, False)):
        holder: list[Workspace] = []

        def greeted(holder: list[Workspace] = holder) -> bool:
            greeting = holder[0].get("greeting") if holder else None
            return bool(greeting and greeting["text"].startswith("Hello"))

        ctx = Researcher(GOOD_REPLIES, answer_when=greeted, patience=2.0 if overlapped else 0.3)
        ctx.settings = HarnessSettings(concurrency=concurrency)
        ws = Workspace(ctx)
        holder.append(ws)
        status = await run_work(ctx, spec, ws, _pipeline(ctx, ws))
        # the repair of the greeting ran while the researcher thought; without units at once
        # the question came first and held everything (the control)
        assert ctx.ready_when_answered == [overlapped], concurrency
        assert status["greeting"].state is ItemState.green
        assert status["outcome"].state is ItemState.green
        # the item that reads the answer got no agent task: it waited for the answer
        tasks = [e for e in ctx.events if e["type"] == "toy.agent.done"]
        assert [e.get("agent") or e.get("name") for e in tasks] == ["repair-greeting"]


async def test_a_question_that_holds_back_more_items_is_asked_first():
    other = AskOption(id="b", label="B (recommended)", description="b")
    second = Ask("Tone", "Which tone?", (other, AskOption(id="c", label="C", description="c")), "b")

    def write(name):
        return lambda ws, answer: ws.put(name, {"v": answer.option_id}, Actor.user)

    def item(key):
        return ContractItem(key, f"{key}.v", lambda ws: CheckResult(ws.get(key) is not None, "x"))

    spec = replace(
        TOY,
        contract=[*TOY.contract, item("tone"), item("outcome")],
        questions=[
            Question("tone", lambda ws: second, write("tone"), feeds=("tone",)),
            Question("outcome", lambda ws: GOOD, write("outcome"), feeds=("outcome", "tone")),
        ],
    )
    ctx = Researcher(GOOD_REPLIES)
    await _work(ctx, spec)
    assert ctx.asked == [GOOD.text, second.text]  # the outcome holds back two items, tone one


# -- a rewrite in plainer words is never waited for ----------------------------------------------


async def test_a_rewrite_that_has_not_ended_leaves_the_question_in_the_words_of_code():
    never = asyncio.Event()

    async def slow(ctx, ask):
        await never.wait()
        return replace(ask, text="plainer")

    ctx = Researcher(GOOD_REPLIES)
    await _work(ctx, replace(TOY, questions=[_outcome_question(reword=slow)]))
    assert ctx.asked == [GOOD.text]
    (asked,) = _spans(ctx, "question")
    assert asked["result"] == "fallback"


async def test_a_rewrite_that_ended_while_another_question_held_the_gate_is_used():
    async def plain(ctx, ask):
        return replace(ask, text="Which number do you want to explain?")

    first = Question("first", lambda ws: replace(GOOD, text="First?"), lambda ws, a: None)
    rewritten = _outcome_question(reword=plain)
    ctx = Researcher(GOOD_REPLIES, answer_when=lambda: False, patience=0.1)
    await _work(ctx, replace(TOY, questions=[first, rewritten]))
    assert ctx.asked == ["First?", "Which number do you want to explain?"]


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


async def test_an_inbox_id_is_never_given_twice_across_an_answer_and_a_restart():
    ctx = Researcher([])
    journal = Journal(ctx, HarnessState(), persist=False)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    items: list[Any] = []

    async def nothing() -> None:
        return None

    async def queue(pipeline: ActionPipeline) -> None:
        outcome = await pipeline.submit(
            SELECT_SET, {"ids": ["a"]}, Actor.agent, nothing, later=True, on_queued=items.append
        )
        assert outcome is Outcome.queued

    first = ActionPipeline(ctx, Workspace(ctx, journal), policy, "toy", [], lambda: None, journal)
    await queue(first)
    first.resolve(items[-1].id)  # the researcher answered: the inbox is empty again
    await queue(first)
    first.resolve(items[-1].id)
    restarted = Journal(ctx, journal.state.model_copy(deep=True), persist=False)
    second = ActionPipeline(
        ctx, Workspace(ctx, restarted), policy, "toy", [], lambda: None, restarted
    )
    await queue(second)
    assert [item.id for item in items] == ["toy-inbox-1", "toy-inbox-2", "toy-inbox-3"]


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


async def _answer_inside_the_tool(declared: tuple[str, ...]) -> bool:
    """True when the answer wrote ``note`` while the agent's tool, which writes it too and
    declares ``declared``, was running."""
    import threading
    import time

    from logos_engine import Tool

    from .toy_engine import SET_GREETING, GreetingArgs

    started = threading.Event()
    times: dict[str, float] = {}

    def slow_greeting(ctx: Any, args: GreetingArgs) -> dict[str, Any]:
        times["tool_start"] = time.monotonic()
        started.set()
        time.sleep(0.3)
        ws = current_workspace()
        ws.put("note", {"by": "agent"}, Actor.agent)
        ws.put("greeting", {"text": args.text}, Actor.agent)
        times["tool_end"] = time.monotonic()
        return {"ok": True}

    def write_note(ws: Workspace, answer: Answer) -> None:
        times["answer"] = time.monotonic()
        ws.put("note", {"by": "researcher"}, Actor.user)

    tool = HarnessTool(
        Tool("set_greeting", "Set it.", GreetingArgs, slow_greeting),
        SET_GREETING.name,
        writes=declared,
    )
    question = Question("note", lambda ws: GOOD, write_note, feeds=("note",))
    ctx = Researcher(GOOD_REPLIES, answer_when=started.is_set)
    ctx.settings = HarnessSettings(concurrency=2)
    await _work(ctx, replace(TOY, tools=[tool], questions=[question]))
    return times["tool_start"] < times["answer"] < times["tool_end"]


async def test_an_answer_never_writes_an_object_while_a_tool_of_the_agent_writes_it():
    assert not await _answer_inside_the_tool(("greeting", "note"))
    # the control: a tool that does not declare the object is not held back by the answer
    assert await _answer_inside_the_tool(("greeting",))
