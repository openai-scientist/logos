"""A question to the researcher is a tool that waits like any approval: the SDK's interruption,
the saved state and ``resume``. The response comes with the decision and is one of five kinds
(choose, answer, clarify, delegate, defer); a question not fit to ask runs at once and is refused,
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
    MemorySeal,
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
        seal=MemorySeal(),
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
    # a response needs no prediction, in guided mode too
    done = await runtime(model, [make_ask(got)], record, mode).resume(
        waiting.state, answers={"q1": {"response": "delegate"}}
    )
    assert done.status == "done" and got == [{"response": "delegate", "text": None}]
    (decided,) = record.of_type("approval.decided")
    assert decided["response"] == "delegate" and decided["decision"] == "approved"


@pytest.mark.parametrize(
    ("text", "expected_response"), [("yes", "choose"), ("the bank dataset", "answer")]
)
async def test_answer_only_reason_reaches_the_ask_function(text, expected_response):
    got: list = []
    model = ScriptedModel(
        [[function_call("ask", _args(), call_id="q1")], [assistant_message("thanks")]]
    )
    record = MemoryRecord()
    waiting = await runtime(model, [make_ask(got)], record, Mode.GUIDED).run("go")
    done = await runtime(model, [make_ask(got)], record, Mode.GUIDED).resume(
        waiting.state,
        answers={"q1": {"text": text, "own_reason": "My study context"}},
    )
    assert done.status == "done"
    assert got == [{"response": expected_response, "text": text, "own_reason": "My study context"}]


@pytest.mark.parametrize(
    ("given", "made"),
    [
        ({"response": "choose", "text": "yes"}, {"response": "choose", "text": "yes"}),
        ("no", {"response": "choose", "text": "no"}),
        ("it came from the bank", {"response": "answer", "text": "it came from the bank"}),
        ({"response": "clarify", "text": "what is pdays?"},
         {"response": "clarify", "text": "what is pdays?"}),
        ({"response": "answer", "text": "because", "own_reason": "my reason"},
         {"response": "answer", "text": "because", "own_reason": "my reason"}),
        ({"text": "yes", "own_reason": "my reason"},
         {"response": "choose", "text": "yes", "own_reason": "my reason"}),
        ({"text": "because", "own_reason": "my reason"},
         {"response": "answer", "text": "because", "own_reason": "my reason"}),
        ({"response": "answer", "text": "because", "own_reason": ""},
         {"response": "answer", "text": "because", "own_reason": ""}),
        ({"response": "answer", "text": "because", "own_reason": 7}, None),
        ({"response": "answer", "text": "because", "own_reason": "r" * 4001}, None),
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
