"""The answer, a number and its interval read the same wherever they are printed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_design import rules
from logos_design.reading import _FITS, predicts

from logos_execution.decide import Decision, answer_of
from logos_execution.page import first_page
from logos_execution.report import _answer
from logos_execution.words import Scale
from tests.test_page import SEALED, _contents

PLAN = SimpleNamespace(question=SimpleNamespace(hypothesis={}, text="Early visits help."))


def _both(*, result, answer, size, measure="mean_difference", purpose=None):
    """The first page and the appendix of one study."""
    found = _contents(SEALED | result, measure=measure)
    (design,) = found["designs"]
    design["rule"]["smallest_difference"] = size
    found["question"]["purpose"] = purpose
    found["answers"][0] |= {"answer": answer, "size_that_matters": size, "member": "H1",
                            "causes": [], "results": found["results"]}  # fmt: skip
    scale = Scale(design, found["data"])
    return first_page(found)[0], "\n".join(_answer(found["answers"][0], PLAN, [], scale))


def test_no_because_the_effect_is_small_does_not_deny_the_effect():
    small = {"estimate": 0.5, "low": 0.2, "high": 0.8}
    for text in _both(result=small, answer="no", size=1.0):
        assert "There is a difference, but it is smaller than the size that matters." in text
    around_zero = {"estimate": 0.1, "low": -0.2, "high": 0.4}
    for text in _both(result=around_zero, answer="no", size=1.0):
        assert "The difference, if there is one, is smaller than the size that matters." in text
    other_side = {"estimate": -5.0, "low": -6.0, "high": -4.0}
    for text in _both(result=other_side, answer="no", size=1.0):
        assert "The result goes against it." in text


def test_a_difference_of_shares_has_the_same_unit_in_the_appendix_as_on_the_page():
    result = {"estimate": 0.0643, "low": 0.052, "high": 0.075}
    page, appendix = _both(result=result, answer="yes", size=0.05, measure="risk_difference")
    assert "6.43 percentage points higher" in page or "6.4 percentage points higher" in page
    assert "6.43 percentage points, 95% range 5.2 to 7.5" in appendix
    assert "the size that matters is 5 percentage points" in appendix


@pytest.mark.parametrize(("alpha", "said"), [(0.05, "95%"), (0.025, "97.5%"), (0.1, "90%")])
def test_a_range_is_named_by_the_level_of_the_plan(alpha, said):
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0, "alpha": alpha}
    for text in _both(result=result, answer="yes", size=1.0):
        assert f"{said} range" in text


def test_what_a_rehearsal_may_miss_and_what_counts_as_a_curve_follow_the_level_of_the_plan():
    found = _contents(SEALED)
    tried = {"case": "rows_alike", "missed": 0.77, "draws": 200}
    found["designs"][0]["rehearsed"] = tried
    assert "5% is meant" in first_page(found)[0]
    found["designs"][0]["rehearsed"] = tried | {"meant": 0.1}
    assert "10% is meant" in first_page(found)[0]

    bend = {"at": 0.0, "below": [0, -1, 1], "above": [0, -1, 1], "clear": False, "curve_p": 0.03}
    found = _contents(SEALED | {"bend": bend}, measure="mean_difference")
    found["designs"][0] |= {"groups": None, "exposure": {"column": "dose", "more": "one more"}}
    assert "not a straight line" in first_page(found)[0]
    found["results"][0]["alpha"] = 0.01
    assert "not a straight line" not in first_page(found)[0]


def test_the_wider_range_an_answer_was_read_on_is_printed_beside_the_plain_one():
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0, "read_with": ["a", "b"],
              "rule_says": "better by a size that matters",
              "together": {"low": 0.7, "high": 3.3, "alpha": 0.05 / 3}}  # fmt: skip
    page, appendix = _both(result=result, answer="yes", size=1.0)
    assert "98.33% range" in page and "0.7 higher to 3.3 higher" in page
    assert "98.33% range 0.7 to 3.3" in appendix


PURPOSE = {"use": "decide", "if_a": "Open the clinic early.", "if_b": "Keep the usual hours."}


@pytest.mark.parametrize(
    ("answer", "shown"),
    [("yes", "a"), ("more_unclear_size", "a"), ("no", "b"), ("inconclusive", "ab"),
     ("not_answerable", "ab")],
)  # fmt: skip
def test_the_action_printed_is_the_one_the_person_tied_to_the_answer(answer, shown):
    tied = PURPOSE | {"a_when": ["yes", "more_unclear_size"], "b_when": ["no"]}
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0}
    page, _ = _both(result=result, answer=answer, size=1.0, purpose=tied)
    assert ("Open the clinic early." in page) == ("a" in shown)
    assert ("Keep the usual hours." in page) == ("b" in shown)


def test_actions_nobody_tied_to_an_answer_are_both_printed_and_none_is_chosen():
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0}
    page, _ = _both(result=result, answer="yes", size=1.0, purpose=PURPOSE)
    assert "Open the clinic early." in page and "Keep the usual hours." in page
    assert "nobody said which answer leads to which" in page


@pytest.mark.parametrize("direction", ["increase", "decrease", "differ", "no_difference"])
@pytest.mark.parametrize(
    ("at", "conclusion"),
    [((2.0, 3.0), "better_meaningful"), ((0.5, 3.0), "better_size_unclear"),
     ((-0.5, 0.5), "equivalent"), ((-0.9, -0.1), "equivalent"), ((-3.0, -0.5), "worse"),
     ((-3.0, -2.0), "worse"), ((-3.0, 3.0), "inconclusive")],
)  # fmt: skip
def test_the_plan_reads_a_conclusion_as_the_answer_does(direction, at, conclusion):
    rule = rules.comparison(sesoi=1.0, higher_is_better=True, compared="a", reference="b")
    question = SimpleNamespace(question_type="compare_groups", hypothesis={"direction": direction})
    d = Decision(key="k", conclusion=conclusion, text="", interval=at, estimate=sum(at) / 2,
                 alpha=0.05)  # fmt: skip
    answer = answer_of(d, SimpleNamespace(question=question, analysis=SimpleNamespace(rule=rule)))
    planned = _FITS[predicts(question, rule)][conclusion]
    agree = {"fits": {"yes"}, "fits_side": {"yes", "more_unclear_size"}, "against": {"no"},
             "not_settled": {"inconclusive", "no"}}  # fmt: skip
    assert answer in agree[planned]
    if conclusion == "better_size_unclear" and planned.startswith("fits"):
        assert planned == "fits_side" and answer == "more_unclear_size"
