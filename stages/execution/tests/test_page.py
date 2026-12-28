"""The first page of the report says the finding in plain words, and what makes it doubtful."""

from __future__ import annotations

import pytest

from logos_execution.page import first_page
from logos_execution.report import _limitations

SEALED = {"part": "sealed", "estimate": 0.064, "low": 0.052, "high": 0.075, "level": "confirmation"}


def _contents(*results, answer=None, unit=None, measure="risk_difference", **more):
    results = [
        {"key": f"d/{r['part']}/E1", "design": "d", "result": "E1", "kind": "difference", **r}
        for r in results
    ]
    rows = {"development": 7284, "sealed": 1821}
    return {
        "question": {"question": {"text": "Do early visits change deaths?"}},
        "data": {
            "state": "delivered", "positive_class": "1",
            "dictionary": [{"column": "died", "unit": unit}],
            "cleaning": [{"kind": "convert_units", "columns": ["price"], "cells_changed": 1031,
                          "rows_dropped": 0, "params": {"above": 33720, "factor": 0.01}}],
        },
        "designs": [{
            "design": "d", "question": "Early visits raise deaths.", "outcome": "died",
            "groups": {"a_label": "early", "b_label": "usual"}, "adjust_for": ["age"],
            "rule": {"smallest_difference": 0.06, "higher_is_better": True},
            "estimand": {"measure": measure}, "assignment": "The wards chose.",
        }],
        "coverage": {"runs": [{"design": "d", "part": p, "scope_rows": n}
                              for p, n in rows.items()]},
        "results": results,
        "answers": [{"design": "d", "answer": "more_unclear_size", "level": "confirmation",
                     "part": "sealed", "results": results[-1:], **(answer or {})}],
        **more,
    }  # fmt: skip


def test_the_page_opens_with_the_question_and_the_finding_and_draws_it():
    text, files = first_page(_contents(SEALED, beside={"d": [
        {"analysis": "main"},
        {"analysis": "own:x", "name": "By category", "holds": False, "estimate": 0.006,
         "low": -0.03, "high": 0.042},
    ]}))  # fmt: skip
    assert text.index("Do early visits change deaths?") < text.index("6.4 percentage points higher")
    assert "for early than for usual" in text and "set at 6 percentage points" in text
    assert "**Differs:** By category: 0.6 percentage points" in text
    assert "“The wards chose.”" in text
    assert "price: 1,031 cells divided by 100 (values above 33,720)" in text
    (path, drawn), *_ = files.items()
    assert f"]({path})" in text and b"By category" in drawn


@pytest.mark.parametrize(("first", "last", "says"), [
    # of a hypothesis of no difference, neither settles it: one answer
    (("inconclusive", 0.02, -0.03, 0.07), ("inconclusive", 0.04, 0.01, 0.07), None),
    (("yes", 0.1, 0.07, 0.13), ("more_unclear_size", 0.08, 0.02, 0.14), "not give the same answer"),
    (("more_unclear_size", 0.1, 0.01, 0.19), ("inconclusive", -0.001, -0.2, 0.198),
     "not give the same answer"),
    (("yes", 0.1, 0.07, 0.13), ("no", 0.05, 0.02, 0.08), "disagree"),
    (("yes", 0.1, 0.07, 0.13), ("yes", 0.3, 0.2, 0.4), "disagree"),
])  # fmt: skip
def test_two_looks_are_compared_by_the_answer_the_plan_gives_each(first, last, says):
    keys = ("answer", "estimate", "low", "high")
    rows = (SEALED | {"part": p} | dict(zip(keys, x, strict=True))
            for p, x in (("development", first), ("sealed", last)))  # fmt: skip
    text, _ = first_page(_contents(*rows, answer={"answer": last[0]}))
    if says is None:
        assert "earlier look" not in text
    else:
        assert f"Two looks at the data {'do ' if 'not' in says else ''}{says}" in text
        assert "An earlier look at 7,284 other rows" in text


def test_a_study_whose_runs_gave_no_number_still_ends_with_an_answer_and_why():
    text, files = first_page(_contents(answer={
        "answer": "not_answerable", "results": [], "level": "exploration", "part": None,
        "why_no_result": "The run stopped: timeout.",
    }))  # fmt: skip
    assert "**The run stopped: timeout.**" in text and not files


def test_the_count_adds_up_and_a_number_not_computed_twice_is_said_before_it():
    found = _contents(SEALED)
    found["coverage"]["runs"][1] |= {
        "flow": [
            {"step": "version", "rows": 9105, "dropped": 0},
            {"step": "group_missing", "rows": 1700, "dropped": 121},
            {"step": "outside_groups", "rows": 1700, "dropped": 0},
            {"step": "outcome_missing", "rows": 1690, "dropped": 10},
        ],
        "recount": {"state": "mismatch", "why": "1,690 rows by this count, 1,821 in the result"},
    }
    found["designs"][0]["rehearsed"] = {"case": "rows_alike", "missed": 0.77, "draws": 200}
    text, _ = first_page(found)
    assert (
        "1,821 read for this answer = 1,690 in the comparison + 121 left out because the group was "
        "blank + 10 left out because the outcome was blank."
    ) in text
    assert "once more on 1,690 rows" in text  # the look is said at the rows it analysed
    first = text.index("6.4 percentage points higher")
    assert text.index("Two computations of this result disagree") < first
    assert first < text.index("missed the truth in 77%") < text.index("## How sure this is")


def test_a_final_check_that_settles_nothing_is_not_no_difference():
    first = {"part": "development", "estimate": 0.169, "low": 0.079, "high": 0.259}
    last = SEALED | {"estimate": 0.129, "low": -0.05, "high": 0.309}
    found = _contents(first, last, answer={"answer": "inconclusive"})
    found["designs"][0] |= {"level": "confirmation", "ceiling": {"basis": "sealed_part"},
                            "diagnosis": {"power_at_sesoi": 0.08}}  # fmt: skip
    text, _ = first_page(found)
    assert "Not settled does not mean there is no difference" in text


def test_every_open_point_of_the_reviewer_and_every_limit_of_a_used_column_is_printed():
    found = _contents(SEALED)
    found["designs"][0]["rivals"] = [{"statement": f"Rival {i}."} for i in range(4)]
    found["limitations"] = [
        {"source": "plan", "text": "Known weakness: the wards differ."},
        {"source": "plan", "text": "Not reviewed independently: no model was available."},
        *({"source": "data", "columns": ["age"], "text": f"Age limit {i}."} for i in range(4)),
        {"source": "data", "columns": ["row_number"], "text": "Row numbers."},
        *({"source": "review", "model": "m", "where": "H1", "text": f"Doubt {i}.",
           "harm": "Too sure.", "stands": "no answer"} for i in range(2)),
    ]
    small = {"where": "H1", "text": "A word.", "harm": "", "level": "minor", "stands": "minor"}
    found["reviews"] = [{"state": "done", "model": "m", "points": [small]}]
    found["review_counts"] = "2 important points: 2 with no answer; 1 minor one in the appendix"
    said = first_page(found)[0].split("## What could change this answer")[1].split("##")[0]
    limits, opinion = said.split("What the independent reviewer noted and did not close")
    assert "- H1: Doubt 1. Too sure. How it stands: no answer." in opinion
    assert "A word" not in said
    assert all(f"- Rival {i}." in limits for i in range(4))
    assert all(f"- Age limit {i}." in limits for i in range(4))
    assert "- Not reviewed independently" in limits
    # the plan's and the rows'
    assert "- 2 more: see Limitations in the appendix" in limits
    appendix = "\n".join(_limitations(found))
    assert "wards differ." in appendix and "Row numbers." in appendix
    assert "An independent reviewer (m) noted, on H1: Doubt 1." in appendix
    assert "- On H1: A word." in appendix and "2 with no answer; 1 minor one" in appendix


def test_the_page_says_with_the_number_that_the_weights_of_the_data_are_not_in_the_number():
    found = _contents(SEALED)
    found["designs"][0]["drawing"] = "The data say how the rows were drawn (the weight w)."
    text, _ = first_page(found)
    assert (text.index("6.4 percentage") < text.index("weights of the data are not in this number")
            < text.index("## How sure this is"))  # fmt: skip


def test_a_score_where_lower_is_better_keeps_the_sign_of_the_subtraction():
    """A forest 0.5 below a linear model in RMSE: the page said "forest minus linear is 0.5"."""
    found = _contents(SEALED | {"estimate": -0.5, "low": -0.7, "high": -0.3, "alpha": 0.01,
                                "compared": "c1", "reference": "c0", "metric": "rmse"})  # fmt: skip
    found["designs"][0] |= {
        "groups": None, "estimand": {}, "rule": {"higher_is_better": False},
        "configs": [{"id": "c0", "model": "linear"}, {"id": "c1", "model": "forest"}],
    }  # fmt: skip
    text, _ = first_page(found)
    assert "(forest minus linear; lower is better) is -0.5 (99% range: -0.7 to -0.3)" in text


def test_a_result_nobody_computed_again_says_so():
    run = {"design": "d", "part": "sealed", "scope_rows": 1821,
           "recount": {"state": "unproven", "why": "a model's scores are not computed again"}}
    text, _ = first_page(_contents(SEALED, coverage={"runs": [run]}))
    assert "does not compute this result a second time: a model's scores" in text


def test_no_check_is_read_before_the_answer():
    """Run 1227-133811-e9fd: the page of a right answer opened with the crude number."""
    text, _ = first_page(_contents(SEALED, beside={"d": [
        {"analysis": "x", "name": "Without 26 columns", "holds": False, "estimate": 0.3,
         "low": 0.2, "high": 0.4, "conclusion": "worse"},
    ]}))  # fmt: skip
    assert "## What was found\n\n**The share of rows" in text
    assert text.index("## How sure this is") < text.index("Without 26 columns")
