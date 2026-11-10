import numpy as np
import pandas as pd
import pytest
from logos_contract.handoff import Fitness, SplitKind
from logos_tables.profiling import profile, repeat_gaps, repeated_units

from logos_dataset.data.fitness import fitness
from logos_dataset.data.split import SplitDecision
from logos_dataset.derived import repeated_of
from logos_dataset.reading import Loaded, read_dataset
from tests.support import source_frame


@pytest.fixture
def so(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    return {v.name: v for v in profile(loaded.frame, loaded, settings)}


def _values(variable):
    return {v.value: v for v in variable.values}


def test_jobsat_is_ordinal_numeric_with_na_as_user_missing(so):
    v = so["JobSat"]
    assert (v.type, v.measure, v.measure_source, v.kind) == ("numeric", "ordinal", "code", "single")
    assert v.missing_values == ["NA"] and v.missing_source == "code"
    assert v.summary.n_missing == 10 and v.summary.n_valid == 190
    na = _values(v)["NA"]
    assert na.missing and na.count == 10
    assert v.summary.min == 1 and v.summary.max == 10


def test_yearscode_is_scale_with_two_text_codes(so):
    v = so["YearsCode"]
    assert (v.type, v.measure, v.kind) == ("string", "scale", "single")
    assert "numeric_with_text_codes" in v.flags
    # both text codes have fewer than min_cell rows: one merged entry, no text
    codes = {x.value for x in v.values if not x.missing}
    assert codes == {"<2 levels below min_cell>"}
    assert v.summary.mean is not None and v.summary.n_valid == 192


def test_a_level_below_min_cell_has_no_count(so):
    assert [x.count for x in so["YearsCode"].values if not x.missing] == [None]
    assert all(x.count is not None for x in so["RemoteWork"].values)


def test_language_is_multi_response_on_semicolon(so):
    v = so["LanguageHaveWorkedWith"]
    assert v.kind == "multi_response" and v.delimiter == ";" and v.measure == "nominal"
    assert v.summary.n_distinct == 8 and {x.value for x in v.values} <= set(
        ["Python", "SQL", "Rust", "Go", "Java", "C#", "Kotlin", "Ruby"]
    )


def test_remote_work_is_nominal_with_counts(so):
    v = so["RemoteWork"]
    assert (v.measure, v.kind, v.type) == ("nominal", "single", "string")
    assert [x.value for x in v.values if not x.missing] == [
        "Flexible",
        "Hybrid",
        "In-person",
        "Remote",
    ]
    assert sum(x.count for x in v.values if not x.missing) == 192


def test_comment_is_free_text_with_no_values(so):
    v = so["Comment"]
    assert v.kind == "free_text" and v.role == "none" and v.values == []


def test_email_is_possible_pii_and_lists_nothing(so):
    assert "possible_pii" in so["Email"].flags and so["Email"].values == []


def test_pii_is_found_in_values_even_when_the_name_is_innocent(settings):
    frame = pd.DataFrame({"contact": [f"p{i}@mail.org" for i in range(30)]})
    loaded = Loaded(frame=frame, source=source_frame())
    assert "possible_pii" in profile(frame, loaded, settings)[0].flags


def test_constant_column_is_flagged(so):
    assert "constant" in so["Constant"].flags


def test_response_id_is_an_identifier_with_no_values(so):
    v = so["ResponseId"]
    assert v.kind == "identifier" and v.role == "none" and v.measure == "nominal" and v.values == []


def test_sav_metadata_wins_and_user_missing_comes_from_the_file(sav_file, settings):
    loaded = read_dataset(sav_file, "survey.sav")
    got = {v.name: v for v in profile(loaded.frame, loaded, settings)}
    sat = got["sat"]
    assert (sat.measure, sat.measure_source) == ("ordinal", "file")
    assert sat.missing_values == ["-99"] and sat.missing_source == "file"
    assert sat.label == "Satisfaction" and sat.label_source == "file"
    missing = _values(sat)["-99"]
    assert missing.missing and missing.label == "no answer" and missing.count == 5
    assert _values(sat)["1"].label == "very low"
    assert sat.summary.n_valid == 55 and sat.summary.n_missing == 5
    assert got["age"].measure_source == "file" and got["age"].values == []


def test_high_missing_flag(settings):
    frame = pd.DataFrame({"q": ["a"] * 4 + [""] * 6})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert "high_missing" in v.flags and v.summary.n_missing == 6


def test_date_column(settings):
    frame = pd.DataFrame({"when": [f"2024-01-{d:02d}" for d in range(1, 29)]})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert v.type == "date" and "date" in v.flags and v.measure == "scale"
    assert v.summary.mean is None


def test_repeating_id_column_adds_a_gap(settings):
    frame = pd.DataFrame({"user_id": ["a", "b"] * 10, "x": ["1", "2"] * 10})
    variables = profile(frame, Loaded(frame=frame, source=source_frame()), settings)
    assert repeat_gaps(variables) == [
        "user_id repeats: rows may not be independent (long or panel format); "
        "the linear and logistic regressions cluster their standard errors by it; the other "
        "families treat rows as independent"
    ]


def test_repeated_units_count_units_and_rows_and_skip_a_unique_id(settings):
    frame = pd.DataFrame(
        {
            "user_id": ["a", "b"] * 10,
            "ResponseId": [f"r{i}" for i in range(20)],
            "wave": [f"2024-0{1 + i % 2}-01" for i in range(20)],
        }
    )
    variables = profile(frame, Loaded(frame=frame, source=source_frame()), settings)
    assert repeated_units(variables) == [{"column": "user_id", "n_units": 2, "n_rows": 20}]


#: A question with a column for each side and a confirmed census, so only a repeat can limit it.
QUESTION = [
    {"kind": "exposure", "coverage": "exact", "column": "x", "coverage_by": "researcher"},
    {"kind": "outcome", "coverage": "exact", "column": "y", "coverage_by": "researcher"},
]
SETTLED = {"sampling": "census", "represents": "yes", "confirmed": True}


def test_the_repeat_verdict_names_the_column_and_holds_no_id_value(settings):
    planted = "zz-secret-id-17"
    frame = pd.DataFrame({"user_id": [planted, "b"] * 10, "x": ["1", "2"] * 10})
    variables = profile(frame, Loaded(frame=frame, source=source_frame()), settings)
    repeated = repeated_of(repeated_units(variables), [])
    ok = SplitDecision(kind=SplitKind.three_way, fractions={}, sizes={}, required_n=1, reason="ok")
    verdict, reasons, rules = fitness(QUESTION, SETTLED, [], ok, repeated)
    assert verdict == Fitness.fit_with_limits and rules == ["repeated_units"]
    assert "user_id" in reasons[0] and planted not in reasons[0]
    # Positive control: the matcher finds the planted value where it is present.
    assert planted in str(frame.to_dict()) and planted in f"{reasons[0]} {planted}"


def test_a_survey_with_a_unique_respondent_id_stays_fit(settings):
    frame = pd.DataFrame({"ResponseId": [f"r{i}" for i in range(20)], "x": ["1", "2"] * 10})
    variables = profile(frame, Loaded(frame=frame, source=source_frame()), settings)
    ok = SplitDecision(kind=SplitKind.three_way, fractions={}, sizes={}, required_n=1, reason="ok")
    repeated = repeated_of(repeated_units(variables), [])
    assert fitness(QUESTION, SETTLED, [], ok, repeated)[0] == Fitness.fit


def test_ordinal_values_follow_the_scale_not_the_frequency(settings):
    # 3 is the most frequent level, 1 the least: the scale order is 1, 2, 3, then the missing code
    frame = pd.DataFrame({"q": ["3"] * 8 + ["2"] * 6 + ["1"] * 5 + ["NA"] * 6})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert v.measure == "ordinal"
    assert [x.value for x in v.values] == ["1", "2", "3", "NA"]
    assert v.values[-1].missing


def test_nominal_values_stay_most_frequent_first(settings):
    frame = pd.DataFrame({"q": ["b"] * 8 + ["a"] * 6 + ["c"] * 5})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert [x.value for x in v.values] == ["b", "a", "c"]


def test_near_unique_is_for_text_only(settings):
    numbers = pd.DataFrame({"x": [f"{i}.5" for i in range(100)]})
    v = profile(numbers, Loaded(frame=numbers, source=source_frame()), settings)[0]
    assert v.type == "numeric" and "near_unique" not in v.flags
    words = pd.DataFrame({"x": [f"word{i}" for i in range(100)]})
    v = profile(words, Loaded(frame=words, source=source_frame()), settings)[0]
    assert v.type == "string" and "near_unique" in v.flags


def test_pii_variable_lists_no_value_and_no_text_extreme(settings):
    frame = pd.DataFrame({"first_name": ["Ann", "Bob", "Cy", "Di"] * 10})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert "possible_pii" in v.flags and v.values == [] and v.values_source is None
    assert (v.summary.min, v.summary.max, v.summary.median) == (None, None, None)
    assert v.summary.n_valid == 40 and v.summary.n_distinct == 4


def test_a_numeric_pii_column_keeps_no_statistic_and_no_digit_in_the_card(settings):
    from logos_dataset.card import build_card, render_markdown

    phones = [5_551_230_000 + 37 * i for i in range(40)]
    frame = pd.DataFrame({"phone": phones, "age": list(range(20, 60))})
    loaded = Loaded(frame=frame, source=source_frame())
    variables = profile(frame, loaded, settings)
    v = variables[0]
    assert "possible_pii" in v.flags and v.values == []
    assert (v.summary.min, v.summary.max, v.summary.mean, v.summary.median) == (None,) * 4
    assert (v.summary.p25, v.summary.p75, v.summary.sd) == (None,) * 3
    assert v.summary.n_valid == 40 and v.summary.n_missing == 0
    card = build_card(loaded, variables, settings, {}, [], len(loaded.frame))
    for text in (card.model_dump_json(), render_markdown(card)):
        for phone in phones:
            assert str(phone)[:7] not in text  # no run of the source digits
        assert "age" in text


@pytest.mark.parametrize(
    ("name", "identifier"),
    [
        ("AmountPaid", False),
        ("valid", False),
        ("Android", False),
        ("ResponseId", True),
        ("user_id", True),
        ("ID", True),
        ("id", True),
    ],
)
def test_an_identifier_name_is_a_whole_token(settings, name, identifier):
    frame = pd.DataFrame({name: [f"r{i}" for i in range(30)]})
    v = _profile_one(frame, settings)
    assert (v.kind == "identifier") is identifier


def _profile_one(frame, settings, **loaded_fields):
    loaded = Loaded(frame=frame, source=source_frame(), **loaded_fields)
    return profile(frame, loaded, settings)[0]


def test_a_comment_column_of_distinct_sentences_is_free_text_with_no_values(settings):
    sentences = [
        f"Sentence number {i} says something very personal about case {i}" for i in range(40)
    ]
    v = _profile_one(pd.DataFrame({"comment": sentences}), settings)
    assert (v.kind, v.role, v.values) == ("free_text", "none", [])
    assert "near_unique" in v.flags


def test_no_sentence_reaches_the_card_files_or_the_prompt(settings):
    from logos_contract.artifacts import DataCard

    from logos_dataset.card import build_card, render_markdown

    sentences = [f"Distinct private sentence {i} about someone" for i in range(40)]
    frame = pd.DataFrame({"comment": sentences, "q": ["a", "b"] * 20})
    loaded = Loaded(frame=frame, source=source_frame())
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(loaded.frame))
    card = DataCard.model_validate_json(card.model_dump_json())
    from logos_dataset import describe

    texts = [
        card.model_dump_json(),
        render_markdown(card),
        str(describe.variable_view(card.variables[0].model_dump(mode="json"))),
    ]
    assert all("Distinct private sentence" not in t for t in texts)


def test_a_categorical_column_over_max_levels_lists_no_value(settings):
    frame = pd.DataFrame({"q": [f"level{i % 40}" for i in range(400)]})
    v = _profile_one(frame, settings)
    assert v.values == [] and "many_levels" in v.flags and v.summary.n_distinct == 40


def test_levels_below_min_cell_are_merged_and_their_text_is_not_listed(settings):
    frame = pd.DataFrame(
        {"q": ["common"] * 30 + ["other"] * 20 + ["rare one"] * 2 + ["rare two"] * 3}
    )
    v = _profile_one(frame, settings)
    assert [(x.value, x.count) for x in v.values] == [
        ("common", 30),
        ("other", 20),
        ("<2 levels below min_cell>", None),
    ]
    assert "rare" not in v.model_dump_json()


def test_spss_value_labels_of_rare_levels_are_dropped(settings):
    frame = pd.DataFrame({"q": ["1"] * 20 + ["2"] * 20 + ["3"] * 2 + ["4"] * 3})
    labels = {"q": {"1": "yes", "2": "no", "3": "secret label"}}
    v = _profile_one(frame, settings, value_labels=labels)
    assert [x.label for x in v.values] == ["yes", "no", None]
    assert "secret label" not in v.model_dump_json()


def test_missing_codes_stay_listed_with_their_counts(settings):
    frame = pd.DataFrame({"q": ["1"] * 20 + ["2"] * 20 + ["NA"] * 9 + ["N/A"] * 2})
    v = _profile_one(frame, settings)
    missing = {x.value: x.count for x in v.values if x.missing}
    assert missing == {"NA": 9, "N/A": None}


def test_multi_response_tokens_below_min_cell_are_merged(settings):
    frame = pd.DataFrame(
        {"q": ["Python;SQL"] * 20 + ["Python;Rust"] * 20 + ["Python;Zig"] * 2 + ["Python;Go"] * 3}
    )
    v = _profile_one(frame, settings)
    assert v.kind == "multi_response"
    assert [x.value for x in v.values] == ["Python", "Rust", "SQL", "<2 levels below min_cell>"]
    assert "Zig" not in v.model_dump_json()


def test_the_card_says_min_and_max_are_single_rows(so_csv, settings):
    from logos_dataset.card import SCALE_EXTREMES_CAVEAT, build_card, render_markdown

    loaded = read_dataset(so_csv, "so.csv")
    card = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    assert card.caveats == [SCALE_EXTREMES_CAVEAT]
    assert render_markdown(card).count(SCALE_EXTREMES_CAVEAT) == 1


def _ages(extra):
    ages = np.random.default_rng(7).normal(45, 12, 3000).round(0).clip(18, 80)
    return pd.DataFrame({"age": [f"{a:.1f}" for a in ages] + extra})


def test_flags_a_nine_series_extreme_outside_the_fence(settings):
    v = _profile_one(_ages(["-99.0"] * 90), settings)
    assert "possible_missing_code" in v.flags


def test_does_not_flag_a_plausible_ninety_nine(settings):
    frame = pd.DataFrame({"age": [f"{20 + i % 80}.0" for i in range(3000)]})
    assert "possible_missing_code" not in _profile_one(frame, settings).flags


def _flags(frame, settings, name):
    loaded = Loaded(frame=frame, source=source_frame())
    return next(v for v in profile(frame, loaded, settings) if v.name == name).flags


def _survey_frame():
    n = 200
    return pd.DataFrame(
        {
            "age": [f"{20 + i % 50}" for i in range(n)],
            "income": [f"{1000 + 37 * i}.5" for i in range(n)],
            "pweight": [f"{1 + (i % 7) / 4}" for i in range(n)],
            "psu": [f"p{i % 40}" for i in range(n)],
            "stratum": [f"s{i % 5}" for i in range(n)],
        }
    )


def test_the_design_flags_fire_on_their_named_columns(settings):
    frame = _survey_frame()
    assert "possible_weight" in _flags(frame, settings, "pweight")
    assert "possible_cluster" in _flags(frame, settings, "psu")
    assert "possible_strata" in _flags(frame, settings, "stratum")
    for name in ("age", "income"):
        flags = _flags(frame, settings, name)
        assert not {"possible_weight", "possible_cluster", "possible_strata"} & set(flags)


def test_a_weight_with_a_zero_or_text_is_not_flagged(settings):
    frame = _survey_frame()
    frame.loc[0, "pweight"] = "0"
    assert "possible_weight" not in _flags(frame, settings, "pweight")
    frame["wt"] = ["heavy"] * len(frame)
    assert "possible_weight" not in _flags(frame, settings, "wt")


def test_a_cluster_needs_two_to_half_the_rows_distinct(settings):
    frame = _survey_frame()
    frame["school_a"] = "only"
    frame["school_b"] = [f"s{i}" for i in range(len(frame))]
    assert "possible_cluster" not in _flags(frame, settings, "school_a")
    assert "possible_cluster" not in _flags(frame, settings, "school_b")


def test_strata_over_a_hundred_levels_is_not_flagged(settings):
    frame = pd.DataFrame({"strata": [f"s{i % 150}" for i in range(600)]})
    assert "possible_strata" not in _flags(frame, settings, "strata")


def test_the_card_markdown_states_the_survey_design_or_its_absence(so_csv, settings):
    from logos_contract.artifacts import SurveyDesign

    from logos_dataset.card import build_card, render_markdown

    loaded = read_dataset(so_csv, "so.csv")
    card = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    assumed = "Survey design: none recorded; analyses assume a simple random sample."
    assert assumed in render_markdown(card, attributes={"sampling": "probability"})
    for not_stated in (None, {"sampling": "self_selected"}, {"sampling": "unknown"}):
        text = render_markdown(card, attributes=not_stated)
        assert "simple random sample" not in text
        assert "results describe the rows of this table" in text
    names = [v.name for v in card.variables]
    card = card.model_copy(update={"design": SurveyDesign(weight=names[0], cluster=names[1])})
    text = render_markdown(card)
    assert f"Survey design: weight {names[0]}, cluster {names[1]}" in text
    assert "none recorded" not in text


def test_one_rare_level_is_not_the_total_less_the_listed_counts(settings):
    frame = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 40 + ["rare"] * 2})
    v = _profile_one(frame, settings)
    listed = sum(x.count for x in v.values if x.count is not None)
    # the smallest listed level joins the rare one: the leftover rows are no single level's size
    assert [(x.value, x.count) for x in v.values] == [
        ("a", 50),
        ("<2 levels below min_cell>", None),
    ]
    assert v.summary.n_valid - listed == 42
    assert "rare" not in v.model_dump_json() and '"b"' not in v.model_dump_json()


def test_rare_levels_that_already_hold_min_cell_rows_hide_no_listed_level(settings):
    frame = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 40 + ["r1"] * 3 + ["r2"] * 2})
    v = _profile_one(frame, settings)
    assert [x.value for x in v.values] == ["a", "b", "<2 levels below min_cell>"]


def test_a_column_of_few_rows_publishes_no_statistic(settings):
    few = pd.DataFrame({"n": [1.5, 2.5, 9.0, 40.0]})
    v = _profile_one(few, settings)
    assert v.summary.n_valid == 4 and v.summary.n_distinct == 4
    assert {v.summary.mean, v.summary.sd, v.summary.min, v.summary.median, v.summary.max} == {None}


def test_a_column_at_the_floor_publishes_its_statistics(settings):
    v = _profile_one(
        pd.DataFrame({"n": [float(i) for i in range(2 * settings.min_cell)]}), settings
    )
    assert v.summary.mean is not None and v.summary.median is not None


def test_integer_codes_with_several_levels_are_flagged_as_an_assumed_measure(settings):
    rng = np.random.default_rng(0)
    region = pd.DataFrame({"region": rng.integers(1, 8, 300)})
    v = _profile_one(region, settings)
    assert (v.measure, v.measure_source) == ("ordinal", "code")
    assert "measure_assumed" in v.flags


def test_a_two_level_code_and_a_file_measure_are_not_flagged(settings):
    rng = np.random.default_rng(0)
    binary = _profile_one(pd.DataFrame({"female": rng.integers(0, 2, 300)}), settings)
    assert "measure_assumed" not in binary.flags
    sat = pd.DataFrame({"sat": rng.integers(1, 6, 300)})
    from_file = _profile_one(sat, settings, measures={"sat": "ordinal"})
    assert (from_file.measure_source, "measure_assumed" in from_file.flags) == ("file", False)


def test_open_answers_with_common_replies_are_free_text_outside_the_scope(settings):
    rng = np.random.default_rng(1)
    answers = np.array(["none", "n/a", "good"] + [f"my reason {i} for it" for i in range(400)])
    column = rng.choice(answers, 5000, p=np.r_[[0.25, 0.25, 0.2], np.full(400, 0.3 / 400)])
    v = _profile_one(pd.DataFrame({"why": column}), settings)
    assert (v.kind, v.role, v.values) == ("free_text", "none", [])
    assert "outside_scope" in v.flags
    assert "my reason" not in v.model_dump_json()


def test_a_wide_category_of_short_labels_stays_a_category(settings):
    rng = np.random.default_rng(2)
    labels = [f"country{i}" for i in range(60)]
    column = rng.choice(labels, 5000, p=np.r_[np.full(40, 0.024), np.full(20, 0.002)])
    v = _profile_one(pd.DataFrame({"country": column}), settings)
    assert v.kind == "single" and "outside_scope" not in v.flags


def test_flagged_columns_become_anomalies_with_a_plain_reason(settings):
    from logos_dataset.anomalies import column_anomalies

    rng = np.random.default_rng(0)
    codes = _profile_one(pd.DataFrame({"region": rng.integers(1, 8, 300)}), settings)
    plain = _profile_one(pd.DataFrame({"kind": rng.choice(["a", "b", "c"], 300)}), settings)
    found = column_anomalies([codes, plain])
    assert [(a["id"], a["kind"], a["columns"]) for a in found] == [
        ("measure_assumed:region", "measure_assumed", ["region"])
    ]
    assert "nominal" in found[0]["text"]


def test_a_column_of_personal_data_becomes_an_anomaly(settings):
    from logos_dataset.anomalies import column_anomalies

    emails = [f"person{i}@example.com" for i in range(300)]
    found = column_anomalies([_profile_one(pd.DataFrame({"contact": emails}), settings)])
    assert ("possible_pii:contact", "possible_pii", ["contact"]) in [
        (a["id"], a["kind"], a["columns"]) for a in found
    ]


def test_the_card_splits_a_repeated_unit_whole_and_says_so(settings):
    from logos_tables.split import exploration_mask

    from logos_dataset.card import build_card, render_markdown

    ids = np.repeat([f"u{i}" for i in range(300)], 2)
    frame = pd.DataFrame({"user_id": ids, "x": np.arange(600).astype(str)})
    loaded = Loaded(frame=frame, source=source_frame())
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(frame))
    assert (card.split.method, card.split.unit_column) == ("by_unit", "user_id")
    mask = exploration_mask(len(frame), card.split, frame["user_id"])
    assert pd.Series(mask).groupby(ids).nunique().max() == 1
    assert "by unit of user_id" in render_markdown(card)
    # Positive control: without the unit the same seed splits most pairs.
    by_row = card.split.model_copy(update={"method": "random_rows"})
    assert pd.Series(exploration_mask(len(frame), by_row)).groupby(ids).nunique().max() == 2


def test_the_card_of_a_table_without_a_repeated_unit_splits_by_row(settings):
    from logos_dataset.card import build_card, render_markdown

    frame = pd.DataFrame({"ResponseId": [f"r{i}" for i in range(600)], "x": ["1", "2"] * 300})
    loaded = Loaded(frame=frame, source=source_frame())
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(frame))
    assert (card.split.method, card.split.unit_column) == ("random_rows", None)
    assert "by unit" not in render_markdown(card)
