"""The question contract every Workspace's agent asks by."""

import json

from logos_agent.questions import DETAIL_MAX, question_problem, waits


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


def test_the_researcher_chooses_from_specific_options_never_types():
    one = _ask(options=[{"label": "after", "consequence": "x", "recommended": True}])
    assert _code(question_problem(one)) == "needs_options"
    assert _code(question_problem(_ask(options=[]))) == "needs_options"
    both = [{"label": x, "consequence": "x", "recommended": True} for x in ("after", "before")]
    assert _code(question_problem(_ask(options=both))) == "needs_options"
    assert question_problem(_ask(options=both, pick="several")) is None
    amounts = [{"label": x, "consequence": "", "recommended": False} for x in ("50", "100")]
    assert question_problem(_ask(options=amounts, pick="amount")) is None
    for label in ("I will write it myself", "Other"):
        typing = _ask(options=[
            {"label": label, "consequence": "x", "recommended": True},
            {"label": "before", "consequence": "y", "recommended": False},
        ])  # fmt: skip
        assert _code(question_problem(typing)) == "recommended_is_typing", label
    other = _ask(options=[
        {"label": "before", "consequence": "y", "recommended": True},
        {"label": "Other", "consequence": "x", "recommended": False},
    ])  # fmt: skip
    assert question_problem(other) is None  # Other may be listed, never recommended


def test_a_plain_explanation_may_come_with_the_question_and_is_kept_short():
    assert question_problem(_ask(detail="Whether the call's length is known in time.")) is None
    long = _ask(detail="x" * (DETAIL_MAX + 1))
    assert _code(question_problem(long)) == "detail_too_long"


def test_a_method_is_chosen_and_does_not_wait():
    method = _ask(kind="method")
    assert question_problem(method) is None and waits(method) is False and waits(_ask())
