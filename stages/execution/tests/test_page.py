"""The first page of the report says the finding in plain words, and what makes it doubtful."""

from __future__ import annotations

import pytest
from logos_design.own import MIXED_UP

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


def test_groups_assigned_at_random_are_not_said_to_have_no_draw():
    contents = _contents(SEALED)
    (design,) = contents["designs"]
    assert "read it as an association" in first_page(
        {**contents, "designs": [{**design, "assignment": ""}]}
    )[0]
    drawn = {**design, "estimand": {**design["estimand"], "claim": "causal"}}
    text, _ = first_page({**contents, "designs": [drawn]})
    assert "is the assistant's reading" in text and "association" not in text
    asked = "effect (causal), read from the source as drawn at random: “by lot”"
    drawn["received"] = [{"kind": "claim", "asked": asked}]
    text, _ = first_page({**contents, "designs": [drawn]})
    assert "read from the source as drawn at random: “by lot”. If that is right" in text


def test_a_final_check_that_does_not_meet_the_first_look_says_so():
    first = {"part": "development", "estimate": -0.017, "low": -0.038, "high": 0.004}
    text, _ = first_page(_contents(first, SEALED))
    assert text.index("Two looks at the data disagree") < text.index("**The share of rows")
    assert "earlier look at 7,284 other rows found 1.7 percentage points lower" in text
    near = {"part": "development", "estimate": 0.06, "low": 0.055, "high": 0.065}
    text, files = first_page(_contents(near, SEALED))
    assert "disagree" not in text and "contradict" not in text
    # one main number: the first look's is in the appendix, on the page and in its figure
    assert "7,284" not in text and "0.06" not in text and "6 percentage points higher" not in text
    assert b"The answer" in files["figures/first-page.svg"] and b"look" not in next(
        iter(files.values())
    )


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


def test_two_methods_that_change_places_between_the_looks_are_said_before_the_number():
    of = {"kind": "comparison", "result": "C2-C1", "compared": "C2", "reference": "C1",
          "metric": "roc_auc"}  # fmt: skip
    ahead = of | {"part": "development", "estimate": 0.03, "low": 0.01, "high": 0.05,
                  "answer": "more_unclear_size"}  # fmt: skip
    behind = SEALED | of | {"estimate": -0.01, "low": -0.04, "high": 0.02,
                            "answer": "inconclusive"}  # fmt: skip
    found = _contents(ahead, behind)
    found["designs"][0] |= {"groups": None, "configs": [
        {"id": "C1", "model": "logistic"}, {"id": "C2", "model": "forest"}]}  # fmt: skip
    text, _ = first_page(found)
    assert text.index("Two looks at the data do not") < text.index("The difference in roc auc")
    assert "found 3 percentage points (1 to 5)" in text


def test_a_unit_is_printed_only_when_it_was_recorded():
    mean = SEALED | {"estimate": 22.5, "low": -24.4, "high": 69.4}
    text, _ = first_page(_contents(mean, unit="USD", measure="mean_difference"))
    assert "22.5 USD higher" in text
    text, _ = first_page(_contents(mean, measure="mean_difference"))
    assert "was 22.5 higher" in text


def test_a_study_whose_runs_gave_no_number_still_ends_with_an_answer_and_why():
    text, files = first_page(_contents(answer={
        "answer": "not_answerable", "results": [], "level": "exploration", "part": None,
        "why_no_result": "The run stopped: timeout.",
    }))  # fmt: skip
    assert "**The run stopped: timeout.**" in text and not files


def test_a_final_check_with_no_number_is_said_beside_the_first_look():
    first = {"part": "development", "estimate": -0.017, "low": -0.038, "high": 0.004}
    text, _ = first_page(_contents(first, answer={
        "level": "exploration", "part": "development", "no_final_check": "The memory ran out.",
    }))  # fmt: skip
    assert "The final check gave no number.** The memory ran out." in text and "a lead" in text


def test_the_count_adds_up_and_what_stands_against_the_number_comes_before_it():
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
    first = text.index("6.4 percentage points higher")
    assert text.index("Two computations of this result disagree") < first
    assert text.index("missed the truth in 77% of 200 tries") < first


def test_the_change_with_an_amount_is_said_per_step_and_a_bend_before_the_one_line():
    amount = {"column": "hours", "step": 1, "step_from": "stated",
              "more": "each extra hour of study"}  # fmt: skip

    def page(**more):
        r = SEALED | {"estimate": 0.12, "low": 0.05, "high": 0.19, **more}
        found = _contents(r, unit="points", measure="mean_difference")
        found["designs"][0] |= {"outcome": "died", "groups": None, "exposure": amount}
        return first_page(found)

    text, files = page()
    assert (
        "Each extra hour of study goes with 0.12 points more died (95% range: 0.05 to 0.19)" in text
    )
    assert "not what causes it" in text and b"with more hours" in next(iter(files.values()))
    text, _ = page(low=-0.02)
    assert "0.02 less to 0.19 more, so there may be no relation at all" in text
    bend = {"at": 4.0, "below": [0.5, 0.4, 0.6], "above": [-0.1, -0.2, -0.01], "clear": True}
    text, _ = page(bend=bend)
    assert "not one straight line. Up to 4 of hours" in text and "0.1 points less" in text
    # the one line may fit what was expected where a part goes the other way
    assert "the two parts go opposite ways" in text and "The result fits it" not in text


def _tiny(**more):
    """44 patients, no effect built in: the draw gave 35.6 points (newcomer journey, round 2)."""
    r = {"part": "development", "estimate": 0.356, "low": 0.044, "high": 0.605,
         "level": "exploration", "sensitivity": {"power": 0.11, "exaggeration": 3.48},
         **more}  # fmt: skip
    found = _contents(r, answer={"level": "exploration", "part": "development"})
    found["designs"][0] |= {
        "level": "exploration", "diagnosis": {"power_at_sesoi": 0.1},
        "adjust_for": ["age"],
    }  # fmt: skip
    return found


def test_a_number_from_few_rows_is_read_with_the_plans_own_chance_beside_it():
    text, _ = first_page(_tiny())
    said = text.index("about 10% by the plan, about 11% by the spread of this result")
    assert text.index("## How sure this is") < said < text.index("## What was changed")
    assert "3.5 times its size" in text
    # no cut-off: a good chance is told too, and nothing where the range settles the size
    good = _tiny(sensitivity={"power": 0.87, "exaggeration": 1.08})
    good["designs"][0]["diagnosis"] = {"power_at_sesoi": 0.95}
    assert "about 95% by the plan, about 87% by" in first_page(good)[0]
    text, _ = first_page(_tiny(low=0.08, high=0.605))
    assert "The chance these rows had" not in text


def test_what_an_own_model_scored_on_mixed_up_outcomes_stands_before_the_number():
    told = f"{MIXED_UP} on them “Trees” (C2) scored 0.95 where guessing gives 0.10."
    found = _tiny()
    found["limitations"] = [{"source": "plan", "text": told}]
    text, _ = first_page(found)
    assert text.index("## What was found") < text.index(told) < text.index("35.6")
    assert text.count("mixed up") == 1


def test_a_final_check_that_settles_nothing_is_not_no_difference():
    first = {"part": "development", "estimate": 0.169, "low": 0.079, "high": 0.259}
    last = SEALED | {"estimate": 0.129, "low": -0.05, "high": 0.309}
    found = _contents(first, last, answer={"answer": "inconclusive"})
    found["designs"][0] |= {"level": "confirmation", "ceiling": {"basis": "sealed_part"},
                            "diagnosis": {"power_at_sesoi": 0.08}}  # fmt: skip
    text, _ = first_page(found)
    assert "Not settled does not mean there is no difference" in text


def test_a_limit_of_a_column_the_answer_does_not_use_takes_no_place():
    found = _tiny()
    found["designs"][0]["rivals"] = [{"statement": "The new drug went to younger patients."}]
    found["limitations"] = [
        {"source": "data", "kind": "timing_open", "columns": ["row_number", "age"], "text": "-"},
        {"source": "data", "kind": "other", "columns": ["row_number"], "text": "Row numbers."},
    ]
    text, _ = first_page(found)
    assert "as known before the outcome: age\n" in text and "ow number" not in text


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


def test_each_look_is_said_at_the_rows_it_analysed():
    first = {"part": "development", "estimate": -0.06, "low": -0.10, "high": -0.02}
    found = _contents(first, SEALED)
    for run, used in zip(found["coverage"]["runs"], (4_000, 1_690), strict=True):
        run["flow"] = [{"step": "outcome_missing", "rows": used, "dropped": 131}]
    text, _ = first_page(found)
    assert "at 4,000 other rows" in text and "once more on 1,690 rows" in text


def test_a_number_computed_twice_one_way_is_not_said_to_be_checked_another_way():
    found = _contents(SEALED)
    found["coverage"]["runs"][1]["recount"] = {"state": "match", "interval": True}
    assert "No analysis made another way has checked this number." in first_page(found)[0]


def test_a_check_that_waits_for_the_final_look_is_not_told_as_one_that_failed():
    first = {"part": "development", "estimate": 0.1, "low": 0.05, "high": 0.15}
    fork = {"kind": "fork", "design": "d", "state": "not_delivered", "by": "platform"}
    found = _contents(first, answer={"level": "exploration", "part": "development"},
                      promises=[{**fork, "name": "Before adjustment"}])  # fmt: skip
    found["designs"][0] |= {"level": "confirmation", "ceiling": {"basis": "sealed_part"}}
    text, _ = first_page(found)
    assert "1 planned check will run with the final check: Before adjustment." in text
    text, _ = first_page(found | {"seal": {"opened": True}})
    assert "1 planned check gave no result: Before adjustment." in text


def test_rows_that_repeat_the_same_cases_are_counted_as_cases():
    """An Excel file of repeated visits: 38 patients were read as 125 rows."""
    last = SEALED | {"estimate": -0.097, "low": -0.164, "high": -0.03, "units": 38}
    found = _contents({"part": "development"}, last)
    for run in found["coverage"]["runs"]:
        run["flow"] = [{"step": "outcome_missing", "rows": 125, "dropped": 7}]
    assert "38 separate cases (or stretches of time) stand" in first_page(found)[0]
    found["results"][1]["units"] = 125
    assert "separate cases" not in first_page(found)[0]


def test_the_page_says_first_that_the_weights_of_the_data_are_not_in_the_number():
    found = _contents(SEALED)
    found["designs"][0]["drawing"] = "The data say how the rows were drawn (the weight w)."
    text, _ = first_page(found)
    assert text.index("weights of the data are not in this number") < text.index("6.4 percentage")


def test_a_plan_that_weighs_rows_says_when_nothing_saw_the_weights_used():
    found = _contents(SEALED)
    found["data"]["constraints"] = [{"kind": "weights", "columns": ["w"]}]
    said = "weights of the data were not seen to be used"
    assert said in first_page(found)[0]
    found["coverage"]["runs"][1]["recount"] = {"state": "match", "interval": True}
    assert said not in first_page(found)[0]


def test_a_wave_is_not_read_as_no_relation():
    def page(**bend):
        whole = SEALED | {"estimate": 0.1, "low": -0.2, "high": 0.4}
        bend = {"at": 0.0, "below": [0, -1, 1], "above": [0, -1, 1], "clear": False, **bend}
        found = _contents(whole | {"bend": bend}, measure="mean_difference")
        found["designs"][0] |= {"groups": None, "exposure": {"column": "dose", "more": "one more"}}
        return first_page(found)[0]

    wave = page(curve_p=0.0001)
    assert "not a straight line" in wave and "no relation at all" not in wave
    assert "No curve was found" in page(curve_p=0.4)
    untested = page(curve_p=None)
    assert "Only one bend was looked for" in untested and "no clear sign" not in untested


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


def test_a_final_check_brought_down_says_why_and_is_not_called_a_first_look():
    check = {"part": "sealed", "result": "E1", "holds": False, "estimate": 0.0, "low": -0.03,
             "high": 0.03, "conclusion": "inconclusive"}  # fmt: skip
    # the second only settles less: the number of the result is still inside its range
    beside = {"d": [{**check, "analysis": "f1", "name": "By category"},
                    {**check, "analysis": "f2", "name": "Fewer rows", "high": 0.2}]}  # fmt: skip
    main = SEALED | {"conclusion": "better_size_unclear"}
    text, _ = first_page(_contents(main, beside=beside, answer={
        "level": "exploration", "reasons": ["A second computation gave another answer."],
    }))  # fmt: skip
    opening = text.split("## What was found")[1].strip()  # said before the number
    assert opening.startswith("**A planned check gives another answer.**")
    assert opening.index("By category: 0 percentage points higher (3 lower to 3 higher)") < (
        opening.index("6.4 percentage points higher")
    )
    assert "Fewer rows" not in opening.split("**The share")[0]
    assert "- **Differs:** Fewer rows" in text and "planned checks lead to" not in text
    # every check against a confirmed answer: its level stays, and the warning still comes first
    all_against = _contents(main, beside={"d": [beside["d"][0]]})
    assert all_against["answers"][0]["level"] == "confirmation"
    confirmed = first_page(all_against)[0]
    opening = confirmed.split("## What was found")[1].strip()
    assert opening.startswith("**A planned check gives another answer.**")
    assert "Checked once more on 1,821 rows" in confirmed
    same = {"d": [{**check, "analysis": "f1", "name": "By category", "holds": True}]}
    assert "another answer" not in first_page(_contents(main, beside=same))[0]
    sure = text.split("## How sure")[1]
    assert "A second computation gave another answer." in sure
    assert "first look" not in sure and "were not opened" not in sure


def test_what_removes_the_difference_is_named_beside_the_number():
    """a1fc: video 1,573 USD dearer, and 51 cheaper among stones of one weight. The page said a
    count of checks, not that the weight explains it."""
    check = {"analysis": "rival:2", "name": "Rival 2", "part": "sealed", "result": "E1",
             "holds": False, "estimate": 0.0, "low": -0.03, "high": 0.03,
             "conclusion": "inconclusive"}  # fmt: skip
    found = _contents(SEALED | {"conclusion": "better_size_unclear"}, beside={"d": [check]})
    changed = "Repeat the main analysis with carat added to the adjustment."
    found["designs"][0]["forks"] = [{"id": "rival:2", "change": changed}]
    text, _ = first_page(found)
    found["designs"][0]["forks"][0]["check"] = {"adjust_for": "carat"}
    found["designs"][0]["rivals"] = [{"statement": "Unlike wards."}, {"statement": "The weight."}]
    found["data"]["dictionary"].append({"column": "carat", "meaning": "Diamond weight."})
    text, _ = first_page(found)
    opening = text.split("## How sure")[0]
    assert "- **With carat (Diamond weight) also held equal: 0 percentage points" in opening
    assert "It tests this: “The weight.”" in opening and "Rival 2" not in text
    # the rival a check answers is not repeated, the one nothing answers is printed
    doubts = text.split("## What could change this answer")[1]
    assert "- Unlike wards." in doubts and "The weight." not in doubts


def test_a_conclusion_stands_beside_what_the_results_say():
    text, _ = first_page(_contents(
        SEALED, answer={"member": "H1", "level": "exploration", "reasons": ["Few rows."]},
        conclusions={"H1": "Confirmed (gap-1f): early visits raise deaths by 12.5 points."},
        numbers_not_in_results={"H1": ["12.5"]}, named_in_conclusions={"H1": {"gap-1f": "gap 1"}},
    ))  # fmt: skip
    theirs = text.split("## The researcher's own conclusion")[1]
    assert "what the results say: " in theirs and "It is a lead." in theirs
    assert "Not found among this study's results: 12.5. If it is meant as a result" in theirs
    assert "Confirmed (gap-1f): early" in theirs and "gap-1f is gap 1." in theirs
    text, _ = first_page(_contents(
        SEALED, answer={"member": "H1", "level": "not_usable", "answer": "not_answerable"},
        conclusions={"H1": "Early visits raise deaths."},
    ))  # fmt: skip
    assert "cannot be used" in text
    assert "a lead" not in text.split("## The researcher's own conclusion")[1]


def test_a_final_check_says_the_rows_it_read():
    """A plan blind to every row until the lock keeps none aside."""
    text, _ = first_page(_contents(SEALED))
    assert "Checked once more on 1,821 rows not used to find the answer" in text
    every = {**SEALED, "part": "development"}
    text, _ = first_page(_contents(every, answer={"part": "development"}))
    assert "Read once, on all 7,284 rows, by a plan fixed" in text and "once more" not in text
    lead = {"part": "development", "level": "exploration"}
    text, _ = first_page(_contents(every, answer=lead))
    assert "Not yet checked on data it has not seen: it rests on 7,284 rows." in text


def test_a_result_nobody_computed_again_says_so():
    run = {"design": "d", "part": "sealed", "scope_rows": 1821,
           "recount": {"state": "unproven", "why": "a model's scores are not computed again"}}
    text, _ = first_page(_contents(SEALED, coverage={"runs": [run]}))
    assert "does not compute this result a second time: a model's scores" in text


def test_what_the_kept_papers_said_is_on_the_page_whoever_wrote_the_draft():
    paper = {"label": "paper 1", "title": "Wards in 2019", "kept": True, "quote": "Fewer died.",
             "quote_checked": True}  # fmt: skip
    left_out = {**paper, "label": "paper 2", "title": "Another subject", "kept": False}
    found = _contents(SEALED)
    against = {**paper, "label": "paper 3", "title": "Wards in 2021", "stance": "against",
               "quote": "Made up.", "quote_checked": False}  # fmt: skip
    found["question"]["papers"] = [paper] * 6 + [left_out, against]
    text, _ = first_page(found)
    assert "Wards in 2019. On the expected answer: not said. “Fewer died.”" in text
    assert "Another subject" not in text
    assert "Wards in 2021. On the expected answer: against." in text and "Made up" not in text
    found["question"]["papers"] = [paper]
    assert "nobody said whether this result agrees" in text
    beside = {**paper, "paper": "paper 1", "relation": "differs", "why": "Its wards were small."}
    text, _ = first_page({**found, "literature": [beside]})
    assert "This result beside it: differs. Its wards were small." in text
    assert "nobody said whether" not in text and text.count("Wards in 2019") == 1
