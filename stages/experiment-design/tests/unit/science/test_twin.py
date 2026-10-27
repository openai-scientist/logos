"""The twin: a table drawn from released aggregates only."""

from functools import cache

import numpy as np
import pandas as pd
import pytest
from logos_analysis.frame import build_analysis
from logos_analysis.registry import NotComputedError, estimate
from logos_contract.artifacts import IndexedExperiment, RowFilter, Transform
from logos_tables.relations import relations

from logos_experiment_design.science.twin import draw_twin, fidelity, twin_card

MIN_CELL = 5
DICTIONARY = [
    {"column": "sat", "measure": "ordinal"},
    {"column": "group", "measure": "nominal"},
    {"column": "age", "measure": "scale"},
]
ARGS = {
    "columns": [
        {"name": "age", "kind": "numeric"},
        {"name": "hours", "kind": "numeric"},
        {"name": "group", "kind": "categorical", "levels": ["control", "treated"]},
        {"name": "country", "kind": "categorical"},
        {"name": "sat", "kind": "numeric"},
        {"name": "salary", "kind": "numeric"},
    ],
    "related": ["age", "hours", "group", "sat"],
    "population": [],
    "min_cell": MIN_CELL,
    "max_levels": 3,
}


@cache
def source() -> pd.DataFrame:
    """A table in the text form of a CSV: age and hours are related; the salary is independent."""
    rng = np.random.default_rng(1)
    n = 30_000
    age = np.clip(np.round(rng.normal(38, 11, n)), 18, 70)
    hours = rng.gamma(9, 4.5, n) + 0.3 * (age - 38)
    treated = rng.random(n) < 1 / (1 + np.exp(-(age - 38) / 10))
    country = rng.choice(["A", "B", "C", "D", "E"], n, p=[0.5, 0.3, 0.19, 0.0099, 0.0001])
    frame = pd.DataFrame(
        {
            "age": age,
            "hours": hours,
            "group": np.where(treated, "treated", "control"),
            "country": country,
            "sat": np.clip(np.round(rng.normal(6.5, 2, n)), 0, 10),
            "salary": np.exp(rng.normal(10.5, 0.6, n)),
        }
    )
    return frame.astype(str)


@cache
def release() -> dict:
    return relations(source(), ARGS)


@cache
def card():
    return twin_card(release(), DICTIONARY, MIN_CELL)


def numbers(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(frame[name])


def spearman(first: pd.Series, second: pd.Series) -> float:
    return float(first.rank().corr(second.rank()))


def released_quantiles(name: str) -> dict[float, float]:
    quantiles = release()["columns"][name]["quantiles"]
    return dict(zip(quantiles["levels"], quantiles["values"], strict=True))


def test_card_has_one_variable_per_released_column():
    answer = release()
    twin = card()
    assert [v.name for v in twin.variables] == list(answer["columns"])
    assert twin.n_rows == answer["complete"]
    assert twin.min_cell == MIN_CELL
    assert twin.title == "twin"
    country = twin.variable("country")
    assert country.type == "string"
    assert country.measure == "nominal"
    released = answer["columns"]["country"]
    assert [(v.value, v.count) for v in country.values] == [
        ("A", released["levels"][0]["count"]),
        ("B", released["levels"][1]["count"]),
        ("C", released["levels"][2]["count"]),
        ("<2 levels below min_cell>", released["merged"]["count"]),
    ]


def test_card_summary_of_a_scale_comes_from_the_quantiles():
    hours = card().variable("hours")
    values = released_quantiles("hours")
    assert hours.measure == "scale"  # no dictionary row: a number is a scale
    s = hours.summary
    assert (s.min, s.p25, s.median, s.p75, s.max) == (
        values[0.01],
        values[0.25],
        values[0.5],
        values[0.75],
        values[0.99],
    )
    assert s.n_valid == release()["complete"]
    assert s.n_missing == 0


def test_ordinal_number_is_a_category_in_numeric_order():
    sat = card().variable("sat")
    assert sat.measure == "ordinal"
    assert sat.type == "numeric"
    levels = [v.value for v in sat.values]
    assert levels == [str(i) for i in range(int(levels[0]), int(levels[-1]) + 1)]
    # a scale in the dictionary stays a scale even when its values are whole numbers
    assert card().variable("age").measure == "scale"


def test_marginals_reproduce_the_release():
    answer = release()
    frame = draw_twin(answer, card(), 60_000, 7)
    assert list(frame.columns) == list(answer["columns"])
    assert not frame.isna().any().any()
    country = answer["columns"]["country"]
    counts = {lv["label"]: lv["count"] for lv in country["levels"]}
    counts["<2 levels below min_cell>"] = country["merged"]["count"]
    total = sum(counts.values())
    shares = frame["country"].value_counts(normalize=True)
    for label, count in counts.items():
        assert shares[label] == pytest.approx(count / total, abs=0.006)
    for name, tolerance in (("age", 1.0), ("hours", 0.8), ("salary", 800.0)):
        released = released_quantiles(name)
        drawn = numbers(frame, name)
        for level in (0.05, 0.25, 0.5, 0.75, 0.95):
            assert drawn.quantile(level) == pytest.approx(released[level], abs=tolerance)
        assert drawn.min() >= released[0.01]
        assert drawn.max() <= released[0.99]


def test_integer_columns_stay_whole_numbers():
    frame = draw_twin(release(), card(), 2_000, 1)
    assert all(float(v).is_integer() for v in numbers(frame, "age"))
    assert set(numbers(frame, "sat")) <= set(range(11))
    assert not all(float(v).is_integer() for v in numbers(frame, "hours"))
    assert all("." not in v for v in frame["age"])  # the text of 41 is "41", as a CSV stores it


def test_related_numeric_columns_keep_their_rank_correlation():
    answer = release()
    frame = draw_twin(answer, card(), 60_000, 7)
    columns = answer["correlation"]["columns"]
    released = answer["correlation"]["matrix"][columns.index("age")][columns.index("hours")]
    assert released > 0.2
    assert spearman(numbers(frame, "age"), numbers(frame, "hours")) == pytest.approx(
        released, abs=0.02
    )


def test_outcome_is_independent_of_every_other_column():
    frame = draw_twin(release(), card(), 60_000, 7)
    salary = numbers(frame, "salary")
    for name in ("age", "hours", "sat"):
        assert abs(spearman(salary, numbers(frame, name))) < 0.02
    treated = (frame["group"] == "treated").astype(float)
    assert abs(spearman(salary, treated)) < 0.02


def test_categorical_related_column_follows_the_correlation_in_sign():
    frame = draw_twin(release(), card(), 60_000, 7)
    treated = (frame["group"] == "treated").astype(float)
    assert spearman(numbers(frame, "age"), treated) > 0.3  # released: 0.44


def test_same_seed_gives_the_same_rows():
    first = draw_twin(release(), card(), 500, 11)
    assert first.equals(draw_twin(release(), card(), 500, 11))
    assert not first.equals(draw_twin(release(), card(), 500, 12))


def test_card_and_release_must_name_the_same_columns():
    other = twin_card({**release(), "columns": {"age": release()["columns"]["age"]}}, [], 5)
    with pytest.raises(ValueError, match="different columns"):
        draw_twin(release(), other, 10, 1)


def test_fidelity_is_small_for_a_faithful_twin():
    result = fidelity(draw_twin(release(), card(), 60_000, 7), release())
    assert result["marginal_max_tv"] < 0.02
    # a two-level column has ties; the latent correlation is calibrated for them
    assert result["correlation_max_abs_diff"] < 0.03


def test_two_balanced_binaries_keep_their_released_rank_correlation():
    rng = np.random.default_rng(5)
    table = pd.DataFrame(
        {"a": rng.choice(["x", "y"], 4_000), "b": rng.choice(["u", "v"], 4_000)}
    ).astype(str)
    answer = relations(
        table,
        {
            "columns": [
                {"name": "a", "kind": "categorical", "levels": ["x", "y"]},
                {"name": "b", "kind": "categorical", "levels": ["u", "v"]},
            ],
            "related": ["a", "b"],
            "min_cell": MIN_CELL,
            "max_levels": 3,
        },
    )
    answer["correlation"]["matrix"] = [[1.0, 0.5], [0.5, 1.0]]
    frame = draw_twin(answer, twin_card(answer, [], MIN_CELL), 80_000, 3)
    first = (frame["a"] == "y").astype(float)
    second = (frame["b"] == "v").astype(float)
    assert spearman(first, second) == pytest.approx(0.5, abs=0.03)


def test_fidelity_is_large_for_a_wrong_twin():
    frame = draw_twin(release(), card(), 20_000, 7)
    rng = np.random.default_rng(0)
    wrong = frame.copy()
    wrong["age"] = (numbers(frame, "age") + 12).astype(int).astype(str)  # another distribution
    wrong["hours"] = rng.permutation(wrong["hours"].to_numpy())  # no relation to age
    wrong["country"] = rng.choice(["A", "B", "C"], len(wrong))
    faithful = fidelity(frame, release())
    result = fidelity(wrong, release())
    assert result["marginal_max_tv"] > 0.2
    assert result["correlation_max_abs_diff"] > faithful["correlation_max_abs_diff"] + 0.1


def program(**changes) -> IndexedExperiment:
    base = {
        "experiment_id": "H1-main",
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["primary"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "Hypothesis H1",
        "rows": "all",
        "family": "linear_regression",
        "outcome": ["salary"],
        "exposure": ["group"],
        "reference_level": "control",
        "covariates": ["age"],
    }
    return IndexedExperiment(**{**base, **changes})


def analysis_of(row: IndexedExperiment, n: int = 4_000):
    frame = draw_twin(release(), card(), n, 5)
    return build_analysis(frame, card(), row, np.ones(len(frame), dtype=bool), 0)


def test_linear_regression_runs_on_the_twin():
    result = estimate(analysis_of(program()))
    assert result.metric == "linear_coefficient"
    assert result.n_used == 4_000
    assert np.isfinite(result.value)


def test_population_filter_log_transform_and_binarize_run_on_the_twin():
    row = program(
        exposure=["is_a"],
        reference_level=None,
        covariates=["age"],
        population=[RowFilter(variable="age", min=25, max=50)],
        transforms=[
            Transform(kind="log", variables=["salary"]),
            Transform(kind="binarize", variables=["country"], levels=["A"], into="is_a"),
        ],
    )
    analysis = analysis_of(row)
    age = released_quantiles("age")
    assert age[0.05] < 25 < age[0.5] < 50 < age[0.99]
    assert 0 < len(analysis.frame) < 4_000
    assert analysis.frame["age"].between(25, 50).all()
    assert set(analysis.frame["is_a"]) == {"0", "1"}
    assert analysis.frame["salary"].between(8, 13).all()  # the log of a salary near e**10.5
    result = estimate(analysis)
    assert np.isfinite(result.value)
    assert abs(result.value) < 0.1  # the outcome is independent of the exposure


def test_linear_regression_on_an_ordinal_number_is_refused_as_on_the_real_card():
    with pytest.raises(NotComputedError) as refused:
        estimate(analysis_of(program(outcome=["sat"])))
    assert refused.value.reason == "levels"


def test_rank_family_reads_an_ordinal_number_in_numeric_order():
    analysis = analysis_of(program(family="spearman", outcome=["sat"], exposure=["age"]))
    levels = analysis.levels["sat"]
    assert levels == [str(i) for i in range(int(levels[0]), int(levels[-1]) + 1)]
    assert abs(estimate(analysis).value) < 0.1
