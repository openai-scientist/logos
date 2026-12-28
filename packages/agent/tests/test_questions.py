"""The question contract every Workspace's agent asks by."""

import json

from logos_agent.questions import question_problem, waits


def _ask(**more):
    return {
        "question": "When is the call's length written down?",
        "kind": "fact",
        "context": {"seen": "duration has no missing value"},
        "options": [
            {"label": "after the call", "consequence": "it is left out", "recommended": True},
            {"label": "before the call", "consequence": "it is kept", "recommended": False},
        ],
        **more,
    }


def _code(problem):
    return None if problem is None else json.loads(problem)["code"]


def test_a_question_that_meets_the_contract_may_be_asked():
    assert question_problem(_ask()) is None


def test_each_missing_part_of_the_contract_is_named():
    assert _code(question_problem(_ask(question=" "))) == "missing_question"
    assert _code(question_problem(_ask(kind="guess"))) == "unknown_kind"
    assert _code(question_problem(_ask(context={"seen": ""}))) == "missing_context"


def test_an_open_question_no_recommendation_and_one_option_to_confirm_may_all_be_asked():
    after = {"label": "after the call", "consequence": "it is left out"}
    assert question_problem(_ask(options=[])) is None
    assert question_problem(_ask(options=[after, {"label": "before the call"}])) is None
    assert question_problem(_ask(options=[{**after, "recommended": True}])) is None
    # an answer is kept by the words of the option: one without any cannot be chosen
    assert _code(question_problem(_ask(options=[{"label": " "}]))) == "option_without_label"


def test_a_method_is_chosen_and_does_not_wait():
    method = _ask(kind="method")
    assert question_problem(method) is None and waits(method) is False and waits(_ask())
