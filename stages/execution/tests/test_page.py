"""The first page of the report says the finding in plain words, and what makes it doubtful."""

from __future__ import annotations

import pytest

from logos_execution.page import DETAILS, _by_subgroup, answer_told, first_page
from logos_execution.report import LIMITS_FILE, limits_file
from logos_execution.words import Scale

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
                          "rows_dropped": 0, "params": {"above": 33720, "factor": 0.01},
                          "reason": "The till slips of shop B are in cents."}],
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
    assert "answers otherwise:\n\n- By category: 0.6 percentage points" in text
    assert "“The wards chose.”" in text
    assert "price: 1,031 cells divided by 100 (values above 33,720)" in text
    (path, drawn), *_ = files.items()
    assert f"]({path})" in text and b"By category" in drawn


def test_the_answer_told_before_the_page_is_the_one_the_page_opens_with():
    """1230-094733-d5b7: the assistant read "answer: yes, asked: no" and wrote that the records do
    not settle it, under a page that says there is no difference of that size."""
    flat = {**SEALED, "estimate": -1.0, "low": -3.0, "high": 1.0}
    held = _contents(flat, unit="percent", measure="mean_difference",
                     answer={"answer": "yes", "asked": "no"})  # fmt: skip
    held["designs"][0]["rule"]["smallest_difference"] = 5
    told = answer_told(held, held["answers"][0])
    assert told.startswith("There is no difference as large as 5 percentage points")
    assert told in first_page(held)[0]


def test_an_answer_that_rests_on_a_change_of_unit_says_what_it_holds_on():
    """A person who has the till slips reads their own ground, not that the unit is a guess."""
    check = {"analysis": "as_recorded:price", "name": "With price as it was recorded",
             "holds": False, "conclusion": "inconclusive", "estimate": -0.2, "low": -0.9,
             "high": 0.5}  # fmt: skip
    text, _ = first_page(_contents(SEALED, beside={"d": [{"analysis": "main"}, check]}))
    beside = text[text.index("rests on the change"):text.index("## How sure this is")]
    assert "It holds if that change is right (price: 1,031 cells divided by 100" in beside
    assert "“The till slips of shop B are in cents.”" in beside and "judgement" not in beside


def test_the_page_gives_one_answer_and_nothing_after_the_researchers_words_reads_as_a_yes():
    """After "can I tell my partner the video makes our stones sell for more?" stood "The result
    fits it.", said of the hypothesis (run e80d); then the answer stood there a second time."""
    held = _contents(SEALED)
    held["answers"][0] |= {"member": "h", "asked": "more_unclear_size"}
    held["conclusions"] = {"h": "So the video makes our stones sell for more, right?"}
    text, _ = first_page(held)
    after = text[text.index("sell for more, right?") :]
    assert text.count("The difference asked about is there; whether") == 1
    assert not after.partition("##")[0].replace("sell for more, right?", "").strip()
    assert "fits it" not in text and "goes against it" not in text
    assert "nothing here shows that" not in text  # said with the number: the groups chose
    held["designs"][0]["groups"] = None
    assert "nothing here shows that" in first_page(held)[0]


@pytest.mark.parametrize(("holds", "conclusion", "says"), [
    (False, "inconclusive", "leaves the question open"), (False, "worse", "gives another answer"),
    (True, "better", None),
])  # fmt: skip
def test_an_answer_that_rests_on_a_change_of_unit_says_so_beside_it(holds, conclusion, says):
    """1227-214405-3c9d: 28.8 (-19.8 to 77.4) once 1,031 prices were read as cents, -837 (-3,832 to
    2,158) as recorded; the page said it fourth in a list, and "the result fits it" above."""
    check = {"analysis": "as_recorded:age", "name": "With age as it was recorded", "holds": holds,
             "conclusion": conclusion, "estimate": -0.2, "low": -0.9, "high": 0.5}  # fmt: skip
    text, _ = first_page(_contents(SEALED, beside={"d": [{"analysis": "main"}, check]}))
    beside = text[text.index("6.4 percentage points higher"):text.index("## How sure this is")]
    assert ("rests on the change of unit made in age" in beside) == (says is not None)
    if says:
        assert "that number mixes two units and answers nothing" in beside
        assert says in beside and "20 percentage points lower" in beside
    # told once, also of a design with several results
    assert text.count("20 percentage points lower") == 1
    each = [check | {"result": r} for r in ("E1", "E2")]
    text, _ = first_page(_contents(SEALED, beside={"d": [{"analysis": "main"}, *each]}))
    assert text.count("rests on the change of unit") == int(says is not None)
    assert ("finds for E1, 20 percentage" in text and "; for E2, 20" in text) == (says is not None)
    assert "No analysis made another way" not in text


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


def test_a_doubt_about_the_data_is_told_once_with_how_it_ended():
    found = _contents(SEALED)
    seen = "out of range in age: 14 values above 120"
    rival = {"statement": seen, "why_not": "The clinic says they are typing errors."}
    found["designs"][0]["rivals"] = [rival]
    found["limitations"] = [
        {"source": "data", "kind": "finding_open", "columns": ["age"], "text": seen}
    ]
    said = first_page(found)[0]
    assert said.count(seen) == 1
    assert f"{seen}. Not tried: The clinic says they are typing errors." in said


def test_a_check_that_ran_is_told_with_the_doubt_and_the_rows_it_left_out():
    """The report of 1227-133939-5ea0 lost its doubt about large prices once "price > 0" ran."""
    found = _contents(SEALED)
    design = found["designs"][0]
    design["rivals"] = [
        {"statement": "Large ages", "fork": "rival:1", "leaves_out": [4, 1690]},
        {"statement": "Large ages", "fork": "rival:2"},
        {"statement": "Nobody asked"},
    ]
    design["forks"] = [{"id": "rival:1", "name": "Only the rows where age > 0"},
                       {"id": "rival:2", "name": "Ages in months"}]  # fmt: skip
    found["promises"] = [
        {"kind": "rival", "design": design["design"], "id": f"R{i}", "fork": f"rival:{i}",
         "state": state, "name": "", "why": None}
        for i, state in ((1, "delivered"), (2, "not_delivered"))
    ]  # fmt: skip
    page, said = first_page(found)[0].split(DETAILS)
    told = "Large ages. Tried by: Only the rows where age > 0 (4 of 1,690 open rows left out)"
    assert told in said and "Nobody asked. Nothing in the plan tries it" in page


def test_what_could_turn_the_answer_stays_on_the_first_page():
    """A first cut of the short page left these to the details: 865 missing prices that could
    settle the answer the other way were a count without a size."""
    found = _contents({**SEALED, "bend": {"clear": True, "at": 3.0,
                                          "below": [0.05, 0.03, 0.07], "above": [0.09, 0.07, 0.11]},
                       "if_blanks_differ": ["If the blanks average under 4, it is not settled."],
                       "counted": ["Each ward counts once."]})  # fmt: skip
    found["coverage"]["runs"][1]["recount"] = {"state": "match", "interval": True}
    found["designs"][0] |= {
        "rivals": [{"statement": "Large ages", "fork": "rival:1"}],
        "forks": [{"id": "rival:1", "name": "Ages under 120"}],
    }
    found["promises"] = [{"kind": "rival", "design": "d", "id": "R1", "fork": "rival:1",
                          "state": "delivered", "name": "", "why": None}]  # fmt: skip
    found["beside"] = {"d": [{"analysis": "rival:1", "name": "Ages under 120", "holds": False,
                              "estimate": -0.02, "low": -0.03, "high": -0.01}]}  # fmt: skip
    found["limitations"] = [
        {"source": "review", "kind": "not_current", "text": "The results changed after it."}
    ]
    page, details = first_page(found)[0].split(DETAILS)
    assert "If the blanks average under 4" in page and "Each ward counts once." in details
    assert "the two parts where it bends were computed once" in page
    assert "- The results changed after it." in page
    assert "Large ages. Tried, with another answer: Ages under 120" in page


@pytest.mark.parametrize("p, why, says", [
    (0.004, None, "The result differs by ward (planned; p = 0.004): A:"),
    (0.3, None, "No clear difference by ward was found (planned; p = 0.3)"),
    (None, "a unit has rows in more than one level", "whether they differ is open: a unit has"),
])  # fmt: skip
def test_a_subgroup_is_read_by_the_test_of_the_difference_alone(p, why, says):
    """Level A is clear and level B is not in all three: that alone says nothing."""
    levels = [{"level": "A", "n": 900, "estimate": 0.08, "low": 0.06, "high": 0.1},
              {"level": "B", "n": 90, "estimate": 0.04, "low": -0.02, "high": 0.1},
              {"level": "C", "n": 3, "why": "too few rows"}]  # fmt: skip
    found = _contents({**SEALED, "subgroups": [
        {"column": "ward", "levels": levels, "p": p, "p_adjusted": p, "why": why}]})  # fmt: skip
    found["results"][0]["subgroups"][0]["blank"] = 800
    found["promises"] = [{"kind": "subgroup", "design": "d", "id": "age", "name": "age",
                          "state": "not_delivered", "why": "x",
                          "detail": "no few levels"}]  # fmt: skip
    page, details = first_page(found)[0].split(DETAILS)
    assert says in page
    assert "- C (3 rows): no number, too few rows" in details
    assert "- blank (800 rows): in no level" in details
    # one that gave nothing is said too, not only kept in the promises
    assert "differs by age was planned and has no answer: no few levels." in page


def test_each_subgroup_reading_says_which_comparison_it_is_of():
    levels = [{"level": x, "n": 90, "estimate": 0.08, "low": 0.06, "high": 0.1} for x in "AB"]
    two = [{"compared": c, "reference": "C1", "subgroups": [
        {"column": "ward", "levels": levels, "p": p, "p_adjusted": p, "why": None}]}
        for c, p in (("C2", 0.004), ("C3", 0.6))]  # fmt: skip
    told, each = _by_subgroup({"configs": [{"id": "C2", "model": "boosted_trees"}]}, two,
                              Scale({}, {}))  # fmt: skip
    assert told[0].startswith("boosted trees against C1: The result differs by ward")
    assert told[1].startswith("C3 against C1: No clear difference by ward")
    assert [x for x in each if x.endswith("By ward:")] == [
        "boosted trees against C1: By ward:", "C3 against C1: By ward:"]  # fmt: skip


def test_every_open_point_of_the_reviewer_and_every_limit_of_a_used_column_is_printed():
    found = _contents(SEALED)
    found["designs"][0]["rivals"] = [{"statement": f"Rival {i}."} for i in range(4)]
    found["limitations"] = [
        {"source": "plan", "text": "Known weakness: the wards differ."},
        {"source": "plan", "text": "Not reviewed independently: no model was available."},
        *({"source": "data", "columns": ["age"], "text": f"Age limit {i}."} for i in range(4)),
        {"source": "data", "columns": ["row_number"], "text": "Row numbers."},
        {"source": "data", "kind": "phase_exit_unmet", "columns": [], "text": "Survey: all read."},
        *({"source": "review", "model": "m", "where": "H1", "text": f"Doubt {i}.",
           "harm": "Too sure.", "stands": "no answer"} for i in range(2)),
        {"source": "review", "model": "m", "where": "Draft", "text": "Doubt since gone.",
         "harm": "", "stands": "the assistant says it is fixed", "fixed": True},
    ]
    small = {"where": "H1", "text": "A word.", "harm": "", "level": "minor", "stands": "minor"}
    found["reviews"] = [{"state": "done", "model": "m", "points": [small]}]
    found["review_counts"] = "2 important points: 2 with no answer; 1 minor one in the appendix"
    page = first_page(found)[0].split(DETAILS)[0]
    said = page.split("## What could change this answer")[1].split("##")[0]
    limits, opinion = said.split("What the independent reviewer noted and did not close")
    assert "- H1: Doubt 1. Too sure. How it stands: no answer." in opinion
    assert "A word" not in said
    # a point on words written again since is counted here, and stands whole in the file
    assert "Doubt since gone" not in said and "nobody checked again: 1, each" in said
    assert all(f"- Rival {i}." in limits for i in range(4))
    assert all(f"- Age limit {i}." in limits for i in range(4))
    # who read the work is said after what may be wrong with it
    assert limits.index("- Rival 3.") < limits.index("- Not reviewed independently")
    # the plan's, the rows' and how the work went
    assert "Survey" not in page
    assert f"- 3 more on record: see `{LIMITS_FILE}`" in limits
    appendix = limits_file(found).decode()
    assert "Doubt since gone." in appendix
    assert "Survey: all read." in appendix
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
