"""The answer, a number and its interval read the same wherever they are printed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_design import rules
from logos_design.reading import says

from logos_execution.decide import Decision, answer_of, read_as
from logos_execution.page import first_page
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
