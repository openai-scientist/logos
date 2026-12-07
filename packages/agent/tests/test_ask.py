"""A question to the researcher is a tool that waits like any approval: the SDK's interruption,
the saved state and ``resume``. The answer comes with the decision; "Tôi không biết" is always one
of the answers; a question not fit to ask runs at once and is refused, so the model fixes it."""

from __future__ import annotations

import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    DONT_KNOW,
    AnswerNotOffered,
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Refused,
    Runtime,
    answer_of,
    tool,
)

ALL_MODES = [Mode.GUIDED, Mode.TOGETHER, Mode.AUTO]


def _check(arguments) -> str | None:
    if arguments.get("kind") == "value" and not arguments.get("recommendation"):
        return "a question about a value needs a recommendation and its consequence"
    return None


def make_ask(got: list):
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=_check,
        words=["answer"],
        title="Hỏi bạn",
    )
    def ask(question: str, kind: str, options: list[str], recommendation: str = "") -> dict:
        """Ask the researcher."""
        reason = _check({"kind": kind, "recommendation": recommendation})
        if reason:
            raise Refused(reason)
        got.append(answer_of())
        return {"answer": answer_of() or ""}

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


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_question_waits_offers_dont_know_and_its_answer_reaches_the_tool(mode):
    got: list = []
    args = {"question": "Is 999 a code?", "kind": "fact", "options": ["yes", "no"]}
    model = ScriptedModel(
        [[function_call("ask", args, call_id="q1")], [assistant_message("thanks")]]
    )
    record = MemoryRecord()
    waiting = await runtime(model, [make_ask(got)], record, mode).run("go")
    assert got == [] and waiting.state is not None
    (asked,) = record.of_type("approval.requested")
    assert asked["options"] == ["yes", "no", DONT_KNOW]
    assert asked["question"] == "Is 999 a code?"

    later = runtime(model, [make_ask(got)], record, mode)
    with pytest.raises(AnswerNotOffered):
        await later.resume(waiting.state, answers={"q1": "maybe"})
    # an answer needs no prediction, in guided mode too
    done = await runtime(model, [make_ask(got)], record, mode).resume(
        waiting.state, answers={"q1": DONT_KNOW}
    )
    assert done.status == "done" and got == [DONT_KNOW]
    (decided,) = record.of_type("approval.decided")
    assert decided["answer"] == DONT_KNOW and decided["decision"] == "approved"


async def test_dont_know_is_offered_even_with_no_option_given():
    model = ScriptedModel(
        [
            [
                function_call(
                    "ask", {"question": "Who?", "kind": "fact", "options": []}, call_id="q"
                )
            ],
            [assistant_message("ok")],
        ]
    )
    record = MemoryRecord()
    await runtime(model, [make_ask([])], record, Mode.TOGETHER).run("go")
    assert record.of_type("approval.requested")[0]["options"] == [DONT_KNOW]


async def test_a_value_question_without_a_recommendation_is_refused_at_once():
    got: list = []
    args = {"question": "Drop them?", "kind": "value", "options": ["yes", "no"]}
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
    assert sent.startswith("refused: a question about a value needs a recommendation")
    assert json.dumps(record.entries)  # the record stays plain JSON
