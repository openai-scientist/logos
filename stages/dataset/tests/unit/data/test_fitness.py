import pytest
from logos_contract.artifacts import Variable
from logos_contract.handoff import Fitness, SplitKind
from logos_contract.handoff_dataset import MEASURE_ASSUMED

from logos_dataset.anomalies import column_anomalies
from logos_dataset.data.fitness import fitness
from logos_dataset.data.split import SplitDecision
from logos_dataset.derived import repeated_of

OK = SplitDecision(kind=SplitKind.three_way, fractions={}, sizes={}, required_n=786, reason="ok")
FEW = SplitDecision(
    kind=SplitKind.none,
    fractions={},
    sizes={},
    required_n=786,
    reason="too few",
    code="too_few_rows",
)


#: What the researcher confirmed about the source, so that no statement adds a limit.
SETTLED = {"sampling": "census", "represents": "yes", "confirmed": True}


def qmap(by="researcher", **coverage):
    return [
        {
            "kind": kind,
            "coverage": coverage.get(kind, "exact"),
            "column": kind[0],
            "coverage_by": by,
        }
        for kind in ("exposure", "outcome", "covariate")
    ]


def test_fit():
    assert fitness(qmap(), SETTLED, [], OK) == (Fitness.fit, [], [])


@pytest.mark.parametrize("coverage", ["exact", "derived"])
@pytest.mark.parametrize("by", ["agent", None], ids=["agent", "no_mark"])
def test_a_coverage_the_researcher_did_not_approve_keeps_a_limit(coverage, by):
    verdict, reasons, rules = fitness(qmap(by=by, exposure=coverage), SETTLED, [], OK)
    assert verdict == Fitness.fit_with_limits and rules == ["coverage_unconfirmed"]
    assert reasons == [
        "the model reads that e measures the exposure, and o measures the outcome; the "
        "researcher has not confirmed it"
    ]


def test_a_proxy_names_the_column_and_what_it_stands_for():
    verdict, reasons, rules = fitness(qmap(exposure="proxy"), SETTLED, [], OK)
    assert verdict == Fitness.fit_with_limits and rules == ["proxy"]
    assert reasons == ["e measures the exposure only approximately"]


def _with_population(by="researcher", coverage="exact"):
    who = {"kind": "population", "coverage": coverage, "column": "p", "coverage_by": by}
    return [*qmap(), who]


def test_a_population_nobody_confirmed_a_confirmed_one_and_a_gap_give_three_answers():
    wrong = fitness(_with_population(by="agent"), SETTLED, [], OK)
    right = fitness(_with_population(by="researcher"), SETTLED, [], OK)
    missing = fitness(_with_population(by=None, coverage="gap"), SETTLED, [], OK)
    assert wrong[0] == Fitness.fit_with_limits and wrong[2] == ["population_unconfirmed"]
    assert "who the question is about" in wrong[1][0] and "has not confirmed" in wrong[1][0]
    assert right == (Fitness.fit, [], [])  # control: the same population, confirmed
    assert missing[0] == Fitness.fit_with_limits and missing[2] == ["population_gap"]
    assert len({tuple(x[2]) for x in (wrong, right, missing)}) == 3


@pytest.mark.parametrize("by", ["agent", None], ids=["agent", "no_mark"])
def test_a_derived_population_nobody_confirmed_keeps_the_limit(by):
    rules = fitness(_with_population(by=by, coverage="derived"), SETTLED, [], OK)[2]
    assert rules == ["population_unconfirmed"]


def test_a_proxy_population_with_no_level_says_the_table_is_not_narrowed():
    whole = _with_population(by="agent", coverage="proxy")
    verdict, reasons, rules = fitness(whole, SETTLED, [], OK)
    assert verdict == Fitness.fit_with_limits and rules == ["population_not_narrowed"]
    assert "p only approximates" in reasons[0] and "every row of the table" in reasons[0]
    narrowed = [*whole[:-1], {**whole[-1], "levels": ["dev"]}]  # control: a level is chosen
    assert "population_not_narrowed" not in fitness(narrowed, SETTLED, [], OK)[2]


def test_a_population_gap_does_not_make_the_data_not_fit():
    verdict, _, _ = fitness(_with_population(by=None, coverage="gap"), SETTLED, [], OK)
    assert verdict == Fitness.fit_with_limits


def test_a_proxy_states_its_own_limit_and_no_second_one_for_the_coverage():
    rules = fitness(qmap(by="agent", exposure="proxy", outcome="proxy"), SETTLED, [], OK)[2]
    assert rules == ["proxy"]


def test_not_fit_on_exposure_gap_or_few_rows():
    verdict, _, rules = fitness(qmap(exposure="gap"), SETTLED, [], OK)
    assert verdict == Fitness.not_fit and rules == ["exposure_or_outcome_gap"]
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], FEW)
    assert verdict == Fitness.not_fit and rules == ["too_few_rows"] and reasons == ["too few"]


def test_a_map_with_no_exposure_requirement_is_not_fit():
    no_exposure = [r for r in qmap() if r["kind"] != "exposure"]
    verdict, reasons, rules = fitness(no_exposure, SETTLED, [], OK)
    assert verdict == Fitness.not_fit and rules == ["exposure_or_outcome_gap"]
    assert reasons == ["no column covers the exposure"]


def test_an_unconfirmed_statement_keeps_a_limit_and_never_gives_fit():
    stated = {"measurement": "instrument", "sampling": "probability", "represents": "yes"}
    verdict, reasons, rules = fitness(qmap(), stated, [], OK)
    assert verdict == Fitness.fit_with_limits
    assert rules == ["sampling_unconfirmed", "measurement_unconfirmed", "attributes_unconfirmed"]
    assert "not confirmed" in reasons[-1] and "a statement that would lift a limit" in reasons[-1]
    assert fitness(qmap(), {**stated, "confirmed": True}, [], OK) == (Fitness.fit, [], [])


@pytest.mark.parametrize("sampling", ["census", "probability"])
def test_a_sampling_that_would_lift_a_limit_is_a_limit_until_the_researcher_confirms_it(sampling):
    stated = {"sampling": sampling, "represents": "yes"}
    _, reasons, rules = fitness(qmap(), stated, [], OK)
    assert "sampling_unconfirmed" in rules and "sample_unknown" not in rules
    assert any("has not confirmed it" in r for r in reasons)
    assert "sampling_unconfirmed" not in fitness(qmap(), {**stated, "confirmed": True}, [], OK)[2]


def test_a_gap_only_a_model_named_limits_the_source_and_does_not_reject_it():
    verdict, reasons, rules = fitness(qmap(by="agent", exposure="gap"), SETTLED, [], OK)
    assert verdict == Fitness.fit_with_limits and "gap_unconfirmed" in rules
    assert "exposure_or_outcome_gap" not in rules
    assert any("not rejected" in r for r in reasons)
    # positive control: the researcher approved the map, so the gap rejects
    verdict, _, rules = fitness(qmap(by="researcher", exposure="gap"), SETTLED, [], OK)
    assert verdict == Fitness.not_fit and rules == ["exposure_or_outcome_gap"]


@pytest.mark.parametrize(
    ("sampling", "represents"),
    [("unknown", "yes"), ("probability", "unknown"), ("census", "no"), (None, None)],
)
def test_a_sample_not_known_to_stand_for_the_larger_set_is_a_limit(sampling, represents):
    stated = {"sampling": sampling, "represents": represents, "confirmed": True}
    verdict, reasons, rules = fitness(qmap(), stated, [], OK)
    assert verdict == Fitness.fit_with_limits and rules == ["sample_unknown"]
    assert "stands for the larger set" in reasons[0]


def test_a_self_selected_sample_states_one_limit_only():
    stated = {"sampling": "self_selected", "represents": "no", "confirmed": True}
    assert fitness(qmap(), stated, [], OK)[2] == ["self_selected"]


@pytest.mark.parametrize(
    ("kind", "code", "share"),
    [(SplitKind.two_way, None, 0.7), (SplitKind.none, "underpowered", 1.0)],
    ids=["exploring", "no_split"],
)
def test_a_confirmation_part_under_the_wanted_rows_is_a_limit(kind, code, share):
    few = SplitDecision(
        kind=kind,
        fractions={"confirmation": share},
        sizes={"confirmation": round(300 * share)},
        required_n=786,
        reason="the rows are few",
        code=code,
    )
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], few)
    assert verdict == Fitness.fit_with_limits and rules == ["underpowered"]
    assert "786" in reasons[0] and str(round(300 * share)) not in reasons[0]


def _without_exploration(confirming: int, code: str | None = "no_exploration") -> SplitDecision:
    return SplitDecision(
        kind=SplitKind.two_way,
        fractions={"confirmation": 0.85, "reserve": 0.15},
        sizes={"confirmation": confirming, "reserve": 150},
        required_n=786,
        reason="no rows are kept for exploration",
        code=code,
    )


def test_giving_up_the_exploration_rows_states_the_limit_and_leaves_the_verdict_as_it_was():
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], _without_exploration(850))
    assert fitness(qmap(), SETTLED, [], _without_exploration(850, code=None))[0] == verdict
    assert verdict == Fitness.fit
    assert rules == ["no_exploration_rows"]
    assert reasons == ["no rows are kept for exploration"]


def test_another_limit_still_lowers_the_verdict_of_a_run_without_exploration_rows():
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], _without_exploration(500))
    assert verdict == Fitness.fit_with_limits
    assert rules == ["no_exploration_rows", "underpowered"] and len(reasons) == 2


def test_a_confirmation_part_with_the_wanted_rows_is_no_limit():
    enough = SplitDecision(
        kind=SplitKind.two_way,
        fractions={"confirmation": 0.85},
        sizes={"confirmation": 900},
        required_n=786,
        reason="ok",
    )
    assert fitness(qmap(), SETTLED, [], enough) == (Fitness.fit, [], [])


def test_a_table_with_too_few_units_to_split_is_a_limit_not_a_rejection():
    few_units = SplitDecision(
        kind=SplitKind.none,
        fractions={},
        sizes={},
        required_n=786,
        reason="the most units a column gives is 4",
        code="too_few_units",
    )
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], few_units)
    assert verdict == Fitness.fit_with_limits and rules == ["too_few_units"]
    assert "the most units a column gives is 4" in reasons[0]


def test_limits_one_reason_each():
    attrs = {
        "measurement": "self_report",
        "design": "cross_section",
        "sampling": "self_selected",
        "confirmed": True,
    }
    verdict, reasons, rules = fitness(
        qmap(outcome="proxy", covariate="gap"), attrs, [{"column": "o"}], OK
    )
    assert verdict == Fitness.fit_with_limits
    assert len(reasons) == 6 == len(rules)
    assert reasons[-3:] == ["self-reported answers", "one cross-section", "self-selected sample"]


def test_the_limits_of_this_question_come_before_those_of_the_design():
    attrs = {"measurement": "self_report", "design": "cross_section", "confirmed": True}
    _, _, rules = fitness(
        qmap(outcome="proxy"), attrs, [{"column": "o"}], OK, incomplete="most rows are lost"
    )
    assert rules == [
        "most_rows_incomplete",
        "proxy",
        "plan_requirement",
        "self_report",
        "cross_section",
        "sample_unknown",
    ]


def test_most_rows_incomplete_is_a_limit_and_never_a_rejection():
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, incomplete="most rows are lost")
    assert verdict == Fitness.fit_with_limits and rules == ["most_rows_incomplete"]
    assert reasons == ["most rows are lost"]
    assert fitness(qmap(), SETTLED, [], OK) == (Fitness.fit, [], [])  # control: none lost
    verdict, _, rules = fitness(qmap(exposure="gap"), SETTLED, [], OK, incomplete="lost")
    assert verdict == Fitness.not_fit and "most_rows_incomplete" not in rules


WAVES = {
    "units": [{"column": "user_id", "n_units": 5, "n_rows": 20}],
    "time_columns": ["wave_date"],
}


def test_a_repeating_id_with_a_date_is_a_limit_that_names_the_column_and_the_consequence():
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, WAVES)
    assert verdict == Fitness.fit_with_limits and rules == ["repeated_units"]
    (reason,) = reasons
    assert "user_id (5 units)" in reason and "longitudinal" in reason
    assert "cluster their standard errors by the unit" in reason
    assert "treat rows as independent" in reason and "too narrow" in reason
    assert "varies within a unit" in reason


def test_a_repeating_id_without_a_time_column_is_still_a_limit():
    repeated = {**WAVES, "time_columns": []}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, repeated)
    assert verdict == Fitness.fit_with_limits and rules == ["repeated_units"]
    assert "longitudinal" not in reasons[0] and "long or panel format" in reasons[0]


def test_no_repeating_id_is_no_limit_even_with_a_date_column():
    nothing = {"units": [], "time_columns": ["wave_date"]}
    assert fitness(qmap(), SETTLED, [], OK, nothing) == (Fitness.fit, [], [])
    assert fitness(qmap(), SETTLED, [], OK, None) == (Fitness.fit, [], [])


def test_a_repeat_never_makes_the_verdict_not_fit():
    verdict, _, rules = fitness(qmap(), SETTLED, [], OK, WAVES)
    assert verdict != Fitness.not_fit
    verdict, _, rules = fitness(qmap(exposure="gap"), SETTLED, [], OK, WAVES)
    assert verdict == Fitness.not_fit and "repeated_units" not in rules


def test_a_declared_panel_or_repeated_cross_section_is_a_limit():
    for design in ("panel", "repeated_cross_section"):
        verdict, reasons, rules = fitness(qmap(), {**SETTLED, "design": design}, [], OK)
        assert verdict == Fitness.fit_with_limits and rules == ["not_independent_rows"]
        assert "not independent" in reasons[0] and "too narrow" in reasons[0]
        assert "cluster their standard errors" in reasons[0]


def test_only_date_columns_carry_time():
    dictionary = [
        {"column": "when", "type": "date", "time_axis": None},
        {"column": "pre", "type": "numeric", "time_axis": "before"},
        {"column": "same", "type": "numeric", "time_axis": "concurrent"},
        {"column": "age", "type": "numeric", "time_axis": None},
    ]
    assert repeated_of(None, dictionary) == {"units": [], "time_columns": ["when"]}


def test_plan_requirement_off_question_columns_is_no_limit():
    assert fitness(qmap(), SETTLED, [{"column": "other"}], OK)[0] == Fitness.fit


def test_a_plan_requirement_on_a_question_column_names_the_column():
    verdict, reasons, rules = fitness(qmap(), SETTLED, [{"column": "o"}, {"column": "other"}], OK)
    assert verdict == Fitness.fit_with_limits and rules == ["plan_requirement"]
    assert reasons == ["a question column needs a plan requirement: o"]


def test_a_unit_break_is_a_limit_that_states_its_text():
    text = "o jumps at month 19"
    jump = {"kind": "unit_break", "columns": ["o", "month"], "text": text}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, anomalies=[jump])
    assert verdict == Fitness.fit_with_limits and rules == ["unit_break"]
    assert reasons == [text]


def test_a_mixed_unit_is_a_limit_that_states_its_text():
    text = "o may not be in one unit"
    mixed = {"kind": "mixed_unit", "columns": ["o", "Currency"], "text": text}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, anomalies=[mixed])
    assert verdict == Fitness.fit_with_limits and rules == ["mixed_unit"]
    assert reasons == [text]


def test_a_near_copy_and_a_scale_shift_are_limits_that_name_their_columns():
    copy = {"kind": "near_copy", "columns": ["o", "exam"]}
    shift = {"kind": "scale_shift", "columns": ["e", "batch"], "levels": ["b2"]}
    other = {"kind": "validity", "columns": ["x"]}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, None, [copy, shift, other])
    assert verdict == Fitness.fit_with_limits and rules == ["near_copy", "scale_shift"]
    assert "o and exam" in reasons[0] and "may be leakage" in reasons[0]
    assert "e where batch is b2" in reasons[1] and "another unit" in reasons[1]
    assert fitness(qmap(), SETTLED, [], OK, None, [other]) == (Fitness.fit, [], [])


@pytest.mark.parametrize(
    "anomaly",
    [
        {"kind": "near_copy", "columns": ["final", "exam"]},
        {"kind": "scale_shift", "columns": ["midterm", "batch"], "levels": ["b2"]},
        {"kind": "unit_break", "columns": ["weight", "month"], "text": "weight jumps"},
        {"kind": "mixed_unit", "columns": ["pay", "Currency"], "text": "pay is in many units"},
    ],
    ids=lambda a: a["kind"],
)
def test_a_numeric_oddity_of_columns_outside_the_question_is_no_limit(anomaly):
    assert fitness(qmap(), SETTLED, [], OK, None, [anomaly]) == (Fitness.fit, [], [])
    touching = {**anomaly, "columns": ["e", anomaly["columns"][1]], "text": "e jumps"}
    assert fitness(qmap(), SETTLED, [], OK, None, [touching])[2] == [anomaly["kind"]]


@pytest.mark.parametrize("kind", ["scale_shift", "unit_break", "mixed_unit"])
def test_a_unit_oddity_whose_grouping_column_is_in_the_question_is_no_limit(kind):
    grouped = {"kind": kind, "columns": ["pay", "e"], "levels": ["b2"], "text": "pay jumps"}
    assert fitness(qmap(), SETTLED, [], OK, None, [grouped]) == (Fitness.fit, [], [])
    measured = {**grouped, "columns": ["e", "Currency"]}  # control: the measured column is asked
    assert fitness(qmap(), SETTLED, [], OK, None, [measured])[2] == [kind]


def test_a_check_that_fails_widely_on_a_question_column_is_a_limit_with_its_numbers():
    wide = {"columns": ["e"], "text": "16807 of the 33780 rows checked (49.8%) fail"}
    off = {"columns": ["other"], "text": "another column fails"}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, wide_failures=[wide, off])
    assert verdict == Fitness.fit_with_limits and rules == ["check_fails_widely"]
    assert reasons == [wide["text"]]
    assert fitness(qmap(), SETTLED, [], OK, wide_failures=[off]) == (Fitness.fit, [], [])


def test_an_assumed_measure_names_no_example_a_stated_scale_contradicts():
    flagged = Variable.model_construct(name="JobSat", flags=[MEASURE_ASSUMED])
    text = column_anomalies([flagged])[0]["text"]
    assert text.startswith("JobSat holds whole numbers") and "confirm the measure" in text
    assert "region" not in text


def test_a_near_copy_never_rejects_a_source_and_many_pairs_are_counted():
    pairs = [{"kind": "near_copy", "columns": ["o", f"b{i}"]} for i in range(6)]
    verdict, reasons, _ = fitness(qmap(), SETTLED, [], OK, None, pairs)
    assert verdict == Fitness.fit_with_limits and "and 2 more pairs" in reasons[0]
    verdict, _, rules = fitness(qmap(exposure="gap"), SETTLED, [], OK, None, pairs)
    assert verdict == Fitness.not_fit and "near_copy" not in rules


def test_a_free_text_or_assumed_measure_anomaly_limits_only_a_question_column():
    text = {"kind": "outside_scope", "columns": ["e"], "text": "e holds free text"}
    codes = {"kind": "measure_assumed", "columns": ["c"], "text": "c may be nominal codes"}
    off = {"kind": "outside_scope", "columns": ["other"], "text": "other holds free text"}
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], OK, None, [text, codes, off])
    assert verdict == Fitness.fit_with_limits and rules == ["outside_scope", "measure_assumed"]
    assert reasons == ["e holds free text", "c may be nominal codes"]
    assert fitness(qmap(), SETTLED, [], OK, None, [off]) == (Fitness.fit, [], [])
