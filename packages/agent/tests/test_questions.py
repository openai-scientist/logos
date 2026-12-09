"""The question contract every Workspace's agent asks by."""

import json

from logos_agent.questions import question_problem, waits


def _ask(**more):
    return {
        "question": "When is the call's length written down?",
        "kind": "fact",
        "context": {"seen": "duration has no missing value", "refs": ["finding-1"]},
        "options": [
            {"label": "after the call", "consequence": "it is left out", "recommended": True},
            {"label": "before the call", "consequence": "it is kept", "recommended": False},
        ],
        "explanation": "only the data's source knows when it is written",
        "safe_default": "treat it as known after the call",
        **more,
    }


def _code(problem):
    return None if problem is None else json.loads(problem)["code"]


def test_a_question_that_meets_the_contract_may_be_asked():
    assert question_problem(_ask()) is None


def test_what_the_agent_can_find_is_sent_back_with_where_to_look():
    refused = json.loads(question_problem(_ask(kind="self_answerable"), sources=["the data"]))
    assert refused["code"] == "find_it_yourself" and refused["sources"] == ["the data"]


def test_each_missing_part_of_the_contract_is_named():
    assert _code(question_problem(_ask(question=" "))) == "missing_question"
    assert _code(question_problem(_ask(kind="guess"))) == "unknown_kind"
    assert _code(question_problem(_ask(context={"seen": "", "refs": []}))) == "missing_context"
    assert _code(question_problem(_ask(explanation=""))) == "missing_explanation"
    assert _code(question_problem(_ask(safe_default=""))) == "missing_safe_default"


def test_the_researcher_chooses_from_specific_options_never_types():
    one = _ask(options=[{"label": "after", "consequence": "x", "recommended": True}])
    assert _code(question_problem(one)) == "needs_options"
    typing = _ask(options=[
        {"label": "I will write it myself", "consequence": "x", "recommended": True},
        {"label": "before", "consequence": "y", "recommended": False},
    ])  # fmt: skip
    assert _code(question_problem(typing)) == "recommended_is_typing"


def test_handing_over_a_question_that_settles_items_must_close_them():
    open_ended = _ask(settles=["steps"])
    assert _code(question_problem(open_ended, settles=["steps"])) == "safe_default_must_close"
    assert question_problem(_ask(settles=["steps"], default_decision="reject"),
                            settles=["steps"]) is None  # fmt: skip
    assert _code(question_problem(_ask(settles=["rows"], default_decision="reject"),
                                  settles=["steps"])) == "safe_default_must_close"  # fmt: skip


def test_a_method_is_chosen_and_does_not_wait():
    method = _ask(kind="method")
    assert question_problem(method) is None and waits(method) is False and waits(_ask())
