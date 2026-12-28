"""The answer, a number and its interval read the same wherever they are printed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_design import rules
from logos_design.reading import says
from logos_design.standard import exact, number

from logos_execution.decide import Decision, answer_of, read_as
from logos_execution.page import first_page
from logos_execution.words import Scale, actions, led_to
from tests.test_page import SEALED, _contents


def _page(*, result, answer, size, measure="mean_difference", purpose=None):
    """The first page of one study."""
    found = _contents(SEALED | result, measure=measure)
    (design,) = found["designs"]
    design["rule"]["smallest_difference"] = size
    found["question"]["purpose"] = purpose
    found["answers"][0] |= {"answer": answer, "size_that_matters": size, "member": "H1",
                            "causes": [], "results": found["results"]}  # fmt: skip
    return first_page(found)[0]


def test_no_because_the_effect_is_small_does_not_deny_the_effect():
    small = {"estimate": 0.5, "low": 0.2, "high": 0.8}
    page = _page(result=small, answer="no", size=1.0)
    assert "There is a difference, but it is smaller than the size that matters." in page
    against = {"estimate": -0.5, "low": -0.8, "high": -0.2, "opposite": True}
    page = _page(result=against, answer="no", size=1.0)
    assert "but it is on the other side and smaller than the size that matters." in page
    around_zero = {"estimate": 0.1, "low": -0.2, "high": 0.4}
    page = _page(result=around_zero, answer="no", size=1.0)
    assert "The difference, if there is one, is smaller than the size that matters." in page
    other_side = {"estimate": -5.0, "low": -6.0, "high": -4.0}
    page = _page(result=other_side, answer="no", size=1.0)
    assert "The result goes against it." in page


def test_a_difference_of_shares_has_the_same_unit_in_the_appendix_as_on_the_page():
    result = {"estimate": 0.0643, "low": 0.052, "high": 0.075}
    page = _page(result=result, answer="yes", size=0.05, measure="risk_difference")
    assert "6.43 percentage points higher" in page or "6.4 percentage points higher" in page
    appendix = Scale({"estimand": {"measure": "risk_difference"}}, {}).result(result, 0.05)
    assert appendix == (
        "6.43 percentage points, 95% range 5.2 to 7.5; the size that matters is 5 percentage points"
    )


@pytest.mark.parametrize(("alpha", "said"), [(0.05, "95%"), (0.025, "97.5%"), (0.1, "90%")])
def test_a_range_is_named_by_the_level_of_the_plan(alpha, said):
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0, "alpha": alpha}
    assert f"{said} range" in _page(result=result, answer="yes", size=1.0)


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
    page = _page(result=result, answer="yes", size=1.0)
    assert "98.33% range" in page and "0.7 higher to 3.3 higher" in page


PURPOSE = {"use": "decide", "if_a": "Open the clinic early.", "if_b": "Keep the usual hours."}


@pytest.mark.parametrize(
    ("answer", "shown"),
    [("yes", "a"), ("more_unclear_size", "a"), ("no", "b"), ("inconclusive", "ab"),
     ("not_answerable", "ab")],
)  # fmt: skip
def test_the_action_printed_is_the_one_the_person_tied_to_the_answer(answer, shown):
    tied = PURPOSE | {"a_when": ["yes", "more_unclear_size"], "b_when": ["no"]}
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0}
    page = _page(result=result, answer=answer, size=1.0, purpose=tied)
    assert ("Open the clinic early." in page) == ("a" in shown)
    said = page.index("Open the clinic" if "a" in shown else "Keep the usual")
    assert page.index("Do early visits") < said < page.index("## What was found")
    assert ("Keep the usual hours." in page) == ("b" in shown)
    assert "you said" not in page  # nothing records these words as the person's
    page = _page(result=result, answer=answer, size=1.0, purpose=tied | {"by": "researcher"})
    assert ("as you said before the result" in page) == (len(shown) == 1)


def test_a_tiny_share_is_never_said_to_be_zero():
    scale = Scale({"estimand": {"measure": "risk_difference"}}, {})
    said = [scale.say(x) for x in scale.of({"estimate": 4e-5, "low": -1e-5, "high": 9e-5})]
    assert said == [f"{x} percentage points" for x in ("0.004", "-0.001", "0.009")]


def test_before_the_answer_each_action_is_told_with_the_answers_it_was_tied_to():
    """A is a name, not "it holds": here the person tied it to a no."""
    tied = PURPOSE | {"a_when": ["no"], "b_when": ["yes"]}
    assert led_to(actions(tied)) == (
        "if the answer is no, Open the clinic early; if the answer is yes, Keep the usual hours"
    )
    assert led_to(actions(PURPOSE)).endswith("(nobody said which answer leads to which)")


def test_actions_nobody_tied_to_an_answer_are_both_printed_and_none_is_chosen():
    result = {"estimate": 2.0, "low": 1.0, "high": 3.0}
    page = _page(result=result, answer="yes", size=1.0, purpose=PURPOSE)
    assert "Open the clinic early." in page and "Keep the usual hours." in page
    assert "nobody said which answer leads to which" in page


@pytest.mark.parametrize(
    ("at", "conclusion", "said"),  # of: increase, decrease, differ, no_difference
    [((2.0, 3.0), "better_meaningful", ("yes", "no", "yes", "no")),
     ((0.5, 3.0), "better_size_unclear",
      ("more_unclear_size", "no", "more_unclear_size", "inconclusive")),
     ((-0.5, 0.5), "equivalent", ("no", "no", "no", "yes")),
     ((-3.0, -0.5), "worse", ("no", "more_unclear_size", "more_unclear_size", "inconclusive")),
     ((-3.0, -2.0), "worse", ("no", "yes", "yes", "no")),
     ((-3.0, 3.0), "inconclusive", ("inconclusive",) * 4)],
)  # fmt: skip
def test_the_plan_and_the_answer_read_a_result_alike(at, conclusion, said):
    """Written by hand: what a range says of each hypothesis when 1 is the size that matters."""
    rule = rules.comparison(sesoi=1.0, higher_is_better=True, compared="a", reference="b")
    word = {"yes": "fits", "more_unclear_size": "fits_side", "no": "against",
            "inconclusive": "not_settled"}  # fmt: skip
    d = Decision(key="k", conclusion=conclusion, text="", interval=at, estimate=sum(at) / 2,
                 alpha=0.05)  # fmt: skip
    asks = ("increase", "decrease", "differ", "no_difference")
    for direction, answer in zip(asks, said, strict=True):
        asked = SimpleNamespace(question_type="compare_groups", hypothesis={"direction": direction})
        plan = SimpleNamespace(question=asked, analysis=SimpleNamespace(rule=rule))
        assert answer_of(d, plan) == answer
        assert says(asked, rule, read_as(d, plan)) == word[answer]


def test_a_number_is_written_by_hand_the_same_way_large_or_small():
    assert [exact(x) for x in (0.00004, 0.034567, 12.5, 12345.6)] == [
        "4e-05", "0.03457", "12.5", "12,346"]  # fmt: skip
    assert [number(x) for x in (0.00004, 0.034567, 12.5, 12345.6)] == [
        "4e-05", "0.035", "12.5", "12,346"]  # fmt: skip
