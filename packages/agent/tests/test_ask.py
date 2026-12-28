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


def test_several_options_are_taken_together_only_where_the_question_offers_it():
    both = {"response": "choose", "text": "yes; no"}
    assert response_of(_args(pick="several"), both) == both
    assert response_of(_args(pick="several"), {**both, "text": "yes; maybe"}) is None
    assert response_of(_args(), both) is None
    odd = [{**OPTIONS[0], "label": x} for x in ("a; b", "c")]
    taken = {"response": "choose", "text": "a; b; c"}
    assert response_of(_args(pick="several", options=odd), taken) == taken


async def test_a_value_question_without_a_recommended_option_is_refused_at_once():
    got: list = []
    args = _args(kind="value", options=[{**o, "recommended": False} for o in OPTIONS])
    model = ScriptedModel(
        [[function_call("ask", args, call_id="q1")], [assistant_message("I will fix it")]]
    )
    record = MemoryRecord()
    done = await runtime(model, [make_ask(got)], record).run("go")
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
    done = await runtime(model, [make_ask(got)], record).run("go")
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
        made = runtime(model, [make_ask(got)], record)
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
        made = runtime(model, [make_ask(got)], record)
        made.settle = lambda: nudged.append(1) or "go on"
        return made

    outcome = await make().run("go")
    while outcome.state is not None:
        call = f"q{len(nudged) - 1}"
        outcome = await make().resume(outcome.state, answers={call: {"response": "defer"}})
    assert len(nudged) == SETTLE_NUDGES


async def test_a_turn_that_ends_with_no_reply_is_asked_for_one():
    """Bench run 1222-181941-93d6: three questions answered in the plan's notes, none in words."""
    model = ScriptedModel([[assistant_message("")], [assistant_message("The rule is saved.")]])
    rt = runtime(model, [make_ask([])], MemoryRecord())
    asked = "Which rule is saved?"
    async for _ in rt.stream(asked, said=asked):
        pass
    assert rt.outcome.output == "The rule is saved." and len(model.calls) == 2


async def test_a_turn_the_platform_started_owes_nobody_a_reply():
    model = ScriptedModel([[assistant_message("")], [assistant_message("again")]])
    await runtime(model, [make_ask([])], MemoryRecord()).run("[platform] Go on.")
    assert len(model.calls) == 1


async def test_a_card_shows_its_reasons_marked_and_the_words_of_the_agent_as_written():
    asked = {"question": "Is a_code right?", "kind": "value", "why": "to know",
             "context": {"seen": "why"}, "options": [
        {"label": "Take a_code", "consequence": "Uses a_code", "recommended": True},
        {"label": "Leave it", "consequence": "Nothing", "recommended": False},
    ]}  # fmt: skip
    ends = [assistant_message("Done: a_code")]
    model = ScriptedModel([[function_call("ask", asked, call_id="q")], ends])
    record, got = MemoryRecord(), []

    def make() -> Runtime:
        made = runtime(model, [make_ask(got)], record)
        made.reasons = lambda context: {**context, "marked": True}
        return made

    outcome = await make().run("go")
    (card,) = record.of_type("approval.requested")
    assert card["question"] == "Is a_code right?" and card["context"]["marked"]
    assert card["options"] == asked["options"]
    await make().resume(outcome.state, answers={"q": {"response": "choose", "text": "Take a_code"}})
    assert [e["text"] for e in record.of_type("message.done")] == ["Done: a_code"]
    assert "How you write for the researcher" in model.calls[0].system_instructions
