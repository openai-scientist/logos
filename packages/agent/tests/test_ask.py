"""A question to the researcher is a tool that waits like any approval: the SDK's interruption,
the saved state and ``resume``. The response comes with the decision and is one of four kinds
(choose, answer, clarify, defer); a question not fit to ask runs at once and is refused,
so the model fixes it; a question ``waits`` lets go (a method the agent chose) runs at once."""

from __future__ import annotations

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    RESPONSES,
    AnswerNotOffered,
    CellDisclosure,
    MemoryRecord,
    Option,
    Refused,
    Runtime,
    answer_of,
    response_of,
    tool,
)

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
        title="Ask you",
    )
    def ask(question: str, kind: str, options: list[Option]) -> dict:
        """Ask the researcher."""
        reason = _check({"kind": kind, "options": [o.model_dump() for o in options]})
        if reason:
            raise Refused(reason)
        got.append(answer_of())
        return answer_of() or {"response": "none"}

    return ask


def runtime(model, tools, record) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="ask",
        record=record,
        disclosure=CellDisclosure(min_cell=5),
    )


def _args(**more) -> dict:
    return {"question": "Is 999 a code?", "kind": "fact", "options": OPTIONS, **more}


async def test_a_question_waits_shows_its_frame_and_its_response_reaches_the_tool():
    got: list = []
    model = ScriptedModel(
        [[function_call("ask", _args(), call_id="q1")], [assistant_message("thanks")]]
    )
    record = MemoryRecord()
    waiting = await runtime(model, [make_ask(got)], record).run("go")
    assert got == [] and waiting.state is not None
    (asked,) = record.of_type("approval.requested")
    assert asked["options"] == OPTIONS and asked["kind"] == "fact"
    assert asked["question"] == "Is 999 a code?" and asked["responses"] == list(RESPONSES)

    later = runtime(model, [make_ask(got)], record)
    with pytest.raises(AnswerNotOffered):  # "choose" names an option the question has not
        await later.resume(waiting.state, answers={"q1": {"response": "choose", "text": "maybe"}})
    with pytest.raises(AnswerNotOffered):  # nobody hands a question to the system any more
        await later.resume(waiting.state, answers={"q1": {"response": "delegate"}})
    done = await runtime(model, [make_ask(got)], record).resume(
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
def test_each_kind_of_response_and_what_it_needs(given, made):
    assert response_of(_args(), given) == made


async def test_a_turn_that_ends_with_no_reply_is_asked_for_one():
    """Bench run 1222-181941-93d6: three questions answered in the plan's notes, none in words."""
    model = ScriptedModel([[assistant_message("")], [assistant_message("The rule is saved.")]])
    rt = runtime(model, [make_ask([])], MemoryRecord())
    asked = "Which rule is saved?"
    async for _ in rt.stream(asked, said=asked):
        pass
    assert rt.outcome.output == "The rule is saved." and len(model.calls) == 2


def test_a_method_waits_for_the_researcher_only_when_the_agent_chose_none():
    from logos_agent import questions

    ways = [{"label": "drop"}, {"label": "keep"}]
    asked = {"question": "Drop or keep?", "kind": "method", "context": {}, "options": ways}
    assert questions.question_problem(asked) is None and questions.waits(asked)
    ways[0]["recommended"] = True
    assert not questions.waits(asked)
