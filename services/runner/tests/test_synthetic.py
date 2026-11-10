import numpy as np
import pandas as pd
import pytest
from logos_analysis.frame import build_analysis
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    Summary,
    SurveyDesign,
    ValueLabel,
    Variable,
)

from logos_runner.synthetic import synthesize
from tests.helpers import experiment

N = 3000


def variable(name, position, measure, summary, **fields) -> Variable:
    return Variable(
        name=name,
        position=position,
        type="numeric" if measure == "scale" else "string",
        measure=measure,
        measure_source="code",
        summary=summary,
        **fields,
    )


def card(**changes) -> DataCard:
    fields = dict(
        title="Survey",
        n_rows=N,
        n_columns=6,
        min_cell=5,
        source=DataSource(filename="s.csv", format="csv", sha256="0" * 64),
        variables=[
            variable(
                "group", 0, "nominal", Summary(n_valid=2700, n_missing=300, n_distinct=3),
                values=[
                    ValueLabel(value="a", count=1500),
                    ValueLabel(value="b", count=900),
                    ValueLabel(value="<2 levels below min_cell>", count=300),
                    ValueLabel(value="NA", count=120, missing=True),
                ],
            ),
            variable(
                "income", 1, "scale",
                Summary(n_valid=2850, n_missing=150, min=0, p25=20, median=35, p75=60, max=500),
                missing_values=["-99"],
            ),
            variable("score", 2, "scale", Summary(n_valid=3000, n_missing=0, mean=5.0, sd=2.0)),
            variable("code", 3, "nominal", Summary(n_valid=3000, n_missing=0, n_distinct=4)),
            variable("note", 4, "nominal", Summary(n_valid=3000, n_missing=0), kind="free_text"),
            variable("blank", 5, "scale", Summary(n_valid=3000, n_missing=0)),
        ],
    )  # fmt: skip
    return DataCard(**(fields | changes))


def test_the_same_seed_gives_equal_frames_and_another_seed_does_not():
    assert synthesize(card(), 7).equals(synthesize(card(), 7))
    assert not synthesize(card(), 7).equals(synthesize(card(), 8))


def test_the_frame_has_one_text_column_per_variable_in_position_order():
    frame = synthesize(card(), 1)
    assert list(frame.columns) == ["group", "income", "score", "code", "note", "blank"]
    assert len(frame) == N
    assert all(isinstance(cell, str) for column in frame for cell in frame[column])


def test_level_and_missing_shares_follow_the_card():
    group = synthesize(card(), 1)["group"]
    empty = (group == "").mean()
    assert empty == pytest.approx((300 - 120) / N, abs=0.03)
    assert (group == "NA").sum() == 120  # a missing-coded entry keeps its count
    valid = group[(group != "") & (group != "NA")]
    assert (valid == "a").mean() == pytest.approx(1500 / 2700, abs=0.03)
    assert (valid == "b").mean() == pytest.approx(900 / 2700, abs=0.03)


def test_a_merged_entry_becomes_distinct_rare_levels_sharing_its_count():
    group = synthesize(card(), 1)["group"]
    rare = group[group.str.startswith("rare_")]
    assert set(rare) == {"rare_1", "rare_2"}
    assert len(rare) / 2700 == pytest.approx(300 / 2700, abs=0.03)


def test_a_hidden_count_is_drawn_as_half_the_minimum_cell():
    hidden = variable(
        "g", 0, "nominal", Summary(n_valid=N, n_missing=0),
        values=[ValueLabel(value="a", count=2995), ValueLabel(value="b")],
    )  # fmt: skip
    column = synthesize(card(n_columns=1, variables=[hidden]), 1)["g"]
    assert 0 < (column == "b").sum() < 30


def test_scale_missing_codes_and_blanks_appear_and_the_median_follows_the_card():
    income = synthesize(card(), 1)["income"]
    assert (income == "-99").sum() == 1  # a code without a count is emitted once
    assert (income == "").sum() == 150
    numbers = pd.to_numeric(income[(income != "") & (income != "-99")])
    iqr = 60 - 20
    assert abs(numbers.median() - 35) < iqr / 10
    assert numbers.between(0, 500).all()
    assert (numbers == numbers.round()).all()  # integer quantiles give whole numbers


def test_a_scale_with_mean_and_sd_is_normal_and_without_a_summary_is_standard_normal():
    frame = synthesize(card(), 1)
    score = pd.to_numeric(frame["score"])
    assert score.mean() == pytest.approx(5.0, abs=0.2)
    assert score.std() == pytest.approx(2.0, abs=0.2)
    blank = pd.to_numeric(frame["blank"])
    assert blank.mean() == pytest.approx(0.0, abs=0.15)
    assert blank.std() == pytest.approx(1.0, abs=0.1)


def test_a_categorical_without_listed_values_is_uniform_over_n_distinct_texts():
    code = synthesize(card(), 1)["code"]
    assert set(code) == {"v1", "v2", "v3", "v4"}
    assert code.value_counts(normalize=True).min() > 0.2


def test_free_text_is_a_unique_text_per_row():
    note = synthesize(card(), 1)["note"]
    assert note.is_unique and note.iloc[3] == "x3"


def test_a_design_weight_without_a_summary_is_all_ones():
    frame = synthesize(card(design=SurveyDesign(weight="blank")), 1)
    assert set(frame["blank"]) == {"1"}


@pytest.mark.parametrize(
    "row",
    [
        dict(family="mean_difference", outcome=["score"], exposure=["code"]),
        dict(family="chi_square", outcome=["group"], exposure=["code"]),
        dict(family="pearson", outcome=["income"], exposure=["score"]),
    ],
    ids=["scale by group", "two categorical", "two scale"],
)
def test_build_analysis_runs_on_the_synthetic_table(row):
    table = synthesize(card(), 1)
    analysis = build_analysis(
        table, card(), experiment(reference_level=None, rows="all", **row), np.ones(N, bool), 1
    )
    assert len(analysis.frame) > 1000
