"""The first page of the report says the finding in plain words, and what makes it doubtful."""

from __future__ import annotations

from logos_execution.page import first_page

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
    assert "assigned at random" in text and "association" not in text


def test_a_final_check_that_contradicts_the_first_look_or_is_too_narrow_says_so():
    first = {"part": "development", "estimate": -0.017, "low": -0.038, "high": 0.004}
    text, _ = first_page(_contents(first, SEALED))
    assert "The two looks disagree" in text and "1,821 against 7,284" in text
    near = {"part": "development", "estimate": 0.06, "low": 0.055, "high": 0.065}
    text, _ = first_page(_contents(near, SEALED))
    assert "disagree" not in text and "narrower" not in text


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
    assert "No number came out" in text and "timeout" in text and not files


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
        "1,821 in this look = 1,690 in the comparison + 121 left out because the group was "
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
        "level": "exploration", "diagnosis": {"adequate": False, "power_at_sesoi": 0.1},
        "adjust_for": ["age"],
    }  # fmt: skip
    return found


def test_a_number_from_few_rows_is_read_with_the_plans_own_chance_beside_it():
    text, _ = first_page(_tiny())
    warned = text.index("Do not act on this number alone")
    assert text.index("35.6 percentage points") < warned < text.index("The hypothesis said")
    assert "a chance of about 10%" in text and "3.5 times too large" in text
    # a clear answer keeps its strength, whatever the plan feared
    text, _ = first_page(_tiny(low=0.08, high=0.605))
    assert "Do not act on this number alone" not in text


def test_a_final_check_that_settles_nothing_gives_the_first_look_and_is_not_no_difference():
    first = {"part": "development", "estimate": 0.169, "low": 0.079, "high": 0.259}
    last = SEALED | {"estimate": 0.129, "low": -0.05, "high": 0.309}
    found = _contents(first, last, answer={"answer": "inconclusive"})
    found["designs"][0] |= {"level": "confirmation", "ceiling": {"basis": "sealed_part"},
                            "diagnosis": {"adequate": False, "power_at_sesoi": 0.08}}  # fmt: skip
    text, _ = first_page(found)
    assert "The first look, at 7,284 rows, gave 16.9 percentage points higher (7.9 higher" in text
    assert "only 1,821 rows, so its range is wider" in text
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
    assert "38 separate cases stand behind this number" in first_page(found)[0]
    found["results"][1]["units"] = 125
    assert "separate cases" not in first_page(found)[0]


def test_the_page_says_first_that_the_weights_of_the_data_are_not_in_the_number():
    found = _contents(SEALED)
    found["designs"][0]["drawing"] = "The data say how the rows were drawn (the weight w)."
    text, _ = first_page(found)
    assert text.index("weights of the data are not in this number") < text.index("6.4 percentage")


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
        "level": "exploration", "reasons": ["1 of the 2 analyses planned beside it contradict it."],
    }))  # fmt: skip
    opening = text.split("## How sure")[0]
    assert "This answer is not steady.** 1 of the 2 planned checks" in opening
    same = {"d": [{**check, "analysis": "f1", "name": "By category", "holds": True}]}
    assert "not steady" not in first_page(_contents(main, beside=same))[0]
    sure = text.split("## How sure")[1]
    assert "1 of the 2 analyses planned beside it contradict it." in sure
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
    assert f"What they changed: {changed}" in text.split("## How sure")[0]


def test_a_conclusion_stands_beside_what_the_results_say():
    text, _ = first_page(_contents(
        SEALED, answer={"member": "H1", "level": "exploration", "reasons": ["Few rows."]},
        conclusions={"H1": "Confirmed: early visits raise deaths by 12.5 points."},
        numbers_not_in_results={"H1": ["12.5"]},
    ))  # fmt: skip
    theirs = text.split("## The researcher's own conclusion")[1]
    assert "what the results say: " in theirs and "It is a lead." in theirs
    assert "No result here gives 12.5" in theirs
    text, _ = first_page(_contents(
        SEALED, answer={"member": "H1", "level": "not_usable", "answer": "not_answerable"},
        conclusions={"H1": "Early visits raise deaths."},
    ))  # fmt: skip
    assert "cannot be used" in text
    assert "a lead" not in text.split("## The researcher's own conclusion")[1]


def test_a_final_check_says_the_rows_it_read():
    """A plan blind to every row until the lock keeps none aside."""
    assert "on the 1,821 rows kept aside, made once" in first_page(_contents(SEALED))[0]
    every = {**SEALED, "part": "development"}
    text, _ = first_page(_contents(every, answer={"part": "development"}))
    assert "final check on all 7,284 rows, made once" in text and "kept aside" not in text


def test_a_result_nobody_computed_again_says_so():
    run = {"design": "d", "part": "sealed", "scope_rows": 1821,
           "recount": {"state": "unproven", "why": "a model's scores are not computed again"}}
    text, _ = first_page(_contents(SEALED, coverage={"runs": [run]}))
    assert "does not compute this result a second time: a model's scores" in text
