"""The answer, a number and its interval read the same wherever they are printed."""

from __future__ import annotations

import pytest
from logos_design import rules
from logos_design.reading import says

from logos_execution.decide import Decision, answer_of, asked_of, read_as
from logos_execution.page import DETAILS, _answered, first_page
from logos_execution.words import Scale
from tests.test_answer import _protocol
from tests.test_page import SEALED, _contents


def _page(*, result, answer, size, measure="mean_difference", purpose=None):
    """The first page of one study."""
    found = _contents(SEALED | result, measure=measure)
    (design,) = found["designs"]
    design["rule"]["smallest_difference"] = size
    found["question"]["purpose"] = purpose
    found["answers"][0] |= {"answer": answer, "asked": answer, "size_that_matters": size,
                            "member": "H1", "causes": [], "results": found["results"]}  # fmt: skip
    return first_page(found)[0]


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
    assert page.index("## How sure this is") < said < page.index(DETAILS)  # the answer first
    assert ("Keep the usual hours." in page) == ("b" in shown)
    assert "you said" not in page  # nothing records these words as the person's
    page = _page(result=result, answer=answer, size=1.0, purpose=tied | {"by": "researcher"})
    assert ("as you said before the result" in page) == (len(shown) == 1)


@pytest.mark.parametrize(
    ("asked", "at", "level", "more", "said", "never"),
    [("yes", (2.0, 3.0), "confirmation", {}, "larger than 1, the size that matters. What causes "
      "it is not shown.", "a lead"),
     ("no", (-0.5, 0.5), "exploration", {}, "no difference as large as 1, the size that matters. "
      "By the rule the plan fixed, that is a full answer for these rows", "causes"),
     ("no", (-3.0, 0.5), "exploration", {}, "as large as 1, the size that matters, on the side "
      "asked about.", "not there"),
     ("no", (-3.0, -0.5), "exploration", {}, "goes the other way", "as large"),
     ("more_unclear_size", (0.5, 3.0), "exploration", {}, "large enough to matter is not settled",
      "larger"),
     ("inconclusive", (-3.0, 3.0), "exploration", {}, "not settled by these rows", "is there"),
     ("yes", (2.0, 3.0), "exploration", {"otherwise": [{"holds_too": ["age"], "rows": "",
                                                                   "leaves_out": []}]},
      "A planned check answers otherwise", "confirmed on"),
     ("yes", (2.0, 3.0), "not_usable", {}, "", "The answer"),
     (None, (2.0, 3.0), "exploration", {}, "", "The answer")],
)  # fmt: skip
def test_the_page_answers_what_was_asked_and_no_more(asked, at, level, more, said, never):
    result = {"key": "k", "estimate": sum(at) / 2, "low": at[0], "high": at[1]}
    design = {"design": "D", "rule": {"smallest_difference": 1.0}, "groups": {"a": 1},
              "estimand": {"measure": "mean_difference", "claim": "association"}}  # fmt: skip
    a = {"design": "D", "part": "development", "asked": asked, "level": level,
         "results": [result]} | more  # fmt: skip
    raw = {"analysis": "as_recorded:x", "name": "With x as it was recorded", "holds": False}
    found = {"coverage": {}, "data": {}, "designs": [design], "beside": {"D": []}, "results": []}
    told = _answered(found, a, design, Scale(design, {}))
    assert said in told and never not in told
    assert bool(told) == bool(said)
    unsure = _answered(found | {"beside": {"D": [raw]}}, a, design, Scale(design, {}))
    assert ("It rests on how values" in unsure) == bool(said)
    # a full answer is one the rule gives and nothing said beside it takes from
    full = level == "exploration" and asked in ("yes", "no") and "otherwise" not in more
    assert (("a full answer" in told) == full) and "a full answer" not in unsure


def test_where_no_one_sentence_holds_the_answer_the_page_says_so():
    """Two slopes of +4 and -4 make one line of about zero: "no difference" would be false."""
    design = {"design": "D", "rule": {"smallest_difference": 1.0}, "groups": {"a": 1},
              "estimand": {"measure": "mean_difference", "claim": "causal"}}  # fmt: skip
    flat = {"key": "k", "estimate": 0.0, "low": -0.5, "high": 0.5, "answer": "no"}
    bent = flat | {"bend": {"clear": True, "at": 5, "below": [4, 3, 5], "above": [-4, -5, -3]}}
    far = {"key": "l", "estimate": 2.5, "low": 2.0, "high": 3.0, "answer": "yes"}
    widened = flat | {"low": -0.9, "high": 0.3, "together": {"low": -1.2, "high": 0.6}}
    found = {"coverage": {}, "data": {}, "designs": [design], "beside": {"D": []}, "results": []}
    for results, said in (([bent], "not one straight line"), ([flat, far], "do not all give"),
                          ([widened], "on the side asked about")):  # fmt: skip
        a = {"design": "D", "part": "development", "asked": "no", "level": "exploration",
             "results": results}  # fmt: skip
        assert said in _answered(found, a, design, Scale(design, {})), said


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
    base = _protocol("increase")

    def planned(direction):
        asked = base.question.model_copy(
            update={"question_type": "compare_groups", "hypothesis": {"direction": direction}})
        analysis = base.analysis.model_copy(update={"rule": rule})
        return base.model_copy(update={"question": asked, "analysis": analysis})

    asks = ("increase", "decrease", "differ", "no_difference")
    for direction, answer in zip(asks, said, strict=True):
        plan = planned(direction)
        assert answer_of(d, plan) == answer
        assert says(plan.question, rule, read_as(d, plan)) == word[answer]
    # what the person asks ("is it there, and enough?") has one answer, however it was written
    for turned, asks in (("below_size", "increase"), ("no_difference", "differ"),
                         ("above_minus_size", "decrease")):  # fmt: skip
        assert asked_of(d, planned(turned)) == answer_of(d, planned(asks)), turned
