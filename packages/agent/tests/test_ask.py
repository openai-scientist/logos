"""A question to the researcher is a tool that waits like any approval: the SDK's interruption,
the saved state and ``resume``. The response comes with the decision and is one of four kinds
(choose, answer, clarify, defer); a question not fit to ask runs at once and is refused,
so the model fixes it; a question ``waits`` lets go (a method the agent chose) runs at once."""

from __future__ import annotations

import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    RESPONSES,
    AnswerNotOffered,
    CellDisclosure,
    MemoryRecord,
    Mode,
    Option,
    Refused,
    Runtime,
    answer_of,
    response_of,
    tool,
)

ALL_MODES = [Mode.GUIDED, Mode.TOGETHER, Mode.AUTO]
OPTIONS = [
    {"label": "yes", "consequence": "999 becomes missing", "recommended": True},
    {"label": "no", "consequence": "999 stays a number", "recommended": False},
]


def _check(arguments) -> str | None:
    if arguments.get("kind") == "value" and not any(
        isinstance(o, dict) and o.get("recommended") for o in arguments.get("options") or []
    ):
        return "a question about a value needs a recommended option"
    return None


def make_ask(got: list):
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=_check,
        waits=lambda a: a.get("kind") != "method",
        words=["response", "text"],
        title="Hỏi bạn",
    )
    def ask(question: str, kind: str, options: list[Option]) -> dict:
        """Ask the researcher."""
        reason = _check({"kind": kind, "options": [o.model_dump() for o in options]})
        if reason:
            raise Refused(reason)
        got.append(answer_of())
        return answer_of() or {"response": "none"}

    return ask


def runtime(model, tools, record, mode) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="ask",
        record=record,
        disclosure=CellDisclosure(),
        mode=mode,
    )


def _args(**more) -> dict:
    return {"question": "Is 999 a code?", "kind": "fact", "options": OPTIONS, **more}


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_question_waits_shows_its_frame_and_its_response_reaches_the_tool(mode):
    got: list = []
    model = ScriptedModel(
        [[function_call("ask", _args(), call_id="q1")], [assistant_message("thanks")]]
    )
    record = MemoryRecord()
    waiting = await runtime(model, [make_ask(got)], record, mode).run("go")
    assert got == [] and waiting.state is not None
    (asked,) = record.of_type("approval.requested")
    assert asked["options"] == OPTIONS and asked["kind"] == "fact"
    assert asked["question"] == "Is 999 a code?" and asked["responses"] == list(RESPONSES)

    later = runtime(model, [make_ask(got)], record, mode)
    with pytest.raises(AnswerNotOffered):  # "choose" names an option the question has not
        await later.resume(waiting.state, answers={"q1": {"response": "choose", "text": "maybe"}})
    with pytest.raises(AnswerNotOffered):  # nobody hands a question to the system any more
        await later.resume(waiting.state, answers={"q1": {"response": "delegate"}})
    # a response needs no prediction, in guided mode too
    done = await runtime(model, [make_ask(got)], record, mode).resume(
        waiting.state, answers={"q1": {"response": "defer"}}
    )
    assert done.status == "done" and got == [{"response": "defer", "text": None}]
    (decided,) = record.of_type("approval.decided")
    assert decided["response"] == "defer" and decided["decision"] == "approved"


@pytest.mark.parametrize(
    ("given", "made"),
    [
        ({"response": "choose", "text": "yes"}, {"response": "choose", "text": "yes"}),
        ("no", {"response": "choose", "text": "no"}),
        ("it came from the bank", {"response": "answer", "text": "it came from the bank"}),
        ({"response": "clarify", "text": "what is pdays?"},
         {"response": "clarify", "text": "what is pdays?"}),
        ({"response": "defer", "text": "ignored"}, {"response": "defer", "text": None}),
        ({"response": "answer"}, None),
        ({"response": "clarify", "text": " "}, None),
        ({"response": "dont_know"}, None),
    ],
)  # fmt: skip
def test_the_five_responses_and_what_each_needs(given, made):
    assert response_of(_args(), given) == made


async def test_a_value_question_without_a_recommended_option_is_refused_at_once():
    got: list = []
    args = _args(kind="value", options=[{**o, "recommended": False} for o in OPTIONS])
    model = ScriptedModel(
        [[function_call("ask", args, call_id="q1")], [assistant_message("I will fix it")]]
    )
    record = MemoryRecord()
    done = await runtime(model, [make_ask(got)], record, Mode.TOGETHER).run("go")
    assert done.status == "done" and got == []
    assert record.of_type("approval.requested") == []
    sent = next(
        item["output"]
        for item in model.last_call.input
        if isinstance(item, dict) and item.get("call_id") == "q1" and "output" in item
    )
    assert sent.startswith("refused: a question about a value needs a recommended option")
    assert json.dumps(record.entries)  # the record stays plain JSON


async def test_a_question_that_does_not_wait_runs_at_once_and_the_turn_goes_on():
    got: list = []
    model = ScriptedModel(
        [[function_call("ask", _args(kind="method"), call_id="m")], [assistant_message("went on")]]
    )
    record = MemoryRecord()
    done = await runtime(model, [make_ask(got)], record, Mode.GUIDED).run("go")
    assert done.status == "done" and got == [None]
    assert record.of_type("approval.requested") == []


async def test_a_turn_resumed_after_a_nudged_run_counts_every_model_call():
    # the answer ends, a nudge starts a new run that asks and waits, the researcher answers:
    # the usage of the turn holds all three model calls, not only the runs after the nudge
    got: list = []
    nudges = iter(["ask your question again"])
    model = ScriptedModel([
        [assistant_message("first answer")],
        [function_call("ask", _args(), call_id="q1")],
        [assistant_message("noted")],
    ])  # fmt: skip
    record = MemoryRecord()

    def make() -> Runtime:
        made = runtime(model, [make_ask(got)], record, Mode.AUTO)
        made.settle = lambda: next(nudges, None)
        return made

    waiting = await make().run("go")
    assert waiting.state is not None
    done = await make().resume(waiting.state, answers={"q1": {"response": "defer"}})
    assert done.status == "done"
    assert record.of_type("usage")[-1]["requests"] == 3


async def test_the_nudges_of_a_turn_are_counted_across_its_resumed_runs():
    # every run ends on a question the researcher answers, then on an answer the settle hook
    # nudges: the nudges stop at SETTLE_NUDGES for the whole turn, not for each resumed run
    from logos_agent.runtime import SETTLE_NUDGES

    got: list = []
    nudged: list = []
    steps = []
    for n in range(SETTLE_NUDGES + 2):
        steps += [
            [assistant_message(f"answer {n}")],
            [function_call("ask", _args(), call_id=f"q{n}")],
        ]
    model = ScriptedModel([*steps, [assistant_message("last")]])
    record = MemoryRecord()

    def make() -> Runtime:
        made = runtime(model, [make_ask(got)], record, Mode.AUTO)
        made.settle = lambda: nudged.append(1) or "go on"
        return made

    outcome = await make().run("go")
    while outcome.state is not None:
        call = f"q{len(nudged) - 1}"
        outcome = await make().resume(outcome.state, answers={call: {"response": "defer"}})
    assert len(nudged) == SETTLE_NUDGES
