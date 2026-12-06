"""The twin: a table drawn from released aggregates only."""

from functools import cache

import numpy as np
import pandas as pd
import pytest
from logos_tables.relations import relations

from logos_analysis.twin import draw_twin, fidelity, twin_card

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


#: The data checks and the dictionary of two outcomes no release reads: a rating with a stated
#: range, and a pass with two allowed labels.
OUTCOME_CHECKS = [
    {"id": "range:sat", "kind": "range", "columns": ["sat"], "params": {"min": 0, "max": 10}},
    {
        "id": "levels:passed",
        "kind": "levels",
        "columns": ["passed"],
        "params": {"allowed": ["no", "yes"]},
    },
]
OUTCOME_DICTIONARY = [
    {"column": "sat", "measure": "scale"},
    {"column": "passed", "measure": "nominal"},
    {"column": "group", "measure": "nominal"},
    {"column": "age", "measure": "scale"},
]
BLIND_ARGS = {**ARGS, "columns": ARGS["columns"][:3], "related": ["age", "hours", "group"]}


def _blind_golden(program, seed):
    from logos_analysis.program import golden
    from logos_analysis.twin import synthetic_outcomes

    answer = relations(source(), BLIND_ARGS)
    assert not {"sat", "passed"} & set(answer["columns"])  # no outcome value is released
    answer = synthetic_outcomes(answer, ["sat", "passed"], OUTCOME_DICTIONARY, OUTCOME_CHECKS)
    card = twin_card(answer, OUTCOME_DICTIONARY, MIN_CELL)
    return answer, golden(program, card, draw_twin(answer, card, 4_000, seed), seed)


@pytest.mark.parametrize(
    ("family", "outcome", "changes"),
    [
        ("linear_regression", "sat", {"covariates": ["age"]}),
        ("mean_difference", "sat", {}),
        ("logistic_regression", "passed", {"event_level": "yes"}),
    ],
)
def test_a_twin_with_an_unreleased_outcome_gives_a_golden_output_stable_by_seed(
    family, outcome, changes
):
    from tests.helpers import experiment

    program = experiment(family=family, outcome=[outcome], reference_level="control", **changes)
    answer, first = _blind_golden(program, 11)
    _, again = _blind_golden(program, 11)
    assert answer["synthetic"] == ["sat", "passed"]
    assert "not_computed" not in first["estimate"], first
    assert first["sha256"] == again["sha256"]
    # positive control: another seed draws another twin, so the hash moves
    assert _blind_golden(program, 12)[1]["sha256"] != first["sha256"]


def test_a_synthetic_rating_stays_in_its_range_around_its_middle():
    from logos_analysis.twin import synthetic_column

    column = synthetic_column("sat", OUTCOME_CHECKS, {}, 1_000)
    values = column["quantiles"]["values"]
    assert min(values) >= 0 and max(values) <= 10 and column["integer"]
    assert column["mean"] == 5 and column["sd"] == pytest.approx(10 / 6)
    labels = synthetic_column("passed", OUTCOME_CHECKS, {}, 1_000)["levels"]
    assert [x["label"] for x in labels] == ["no", "yes"] and labels[0]["count"] == labels[1][
        "count"
    ]
    with pytest.raises(ValueError, match="no synthetic outcome"):
        synthetic_column("other", OUTCOME_CHECKS, {}, 1_000)


def test_a_twin_of_an_outcome_a_transform_makes_draws_the_range_of_its_source():
    from logos_contract.artifacts import Transform

    from logos_analysis.program import golden, outcome_sources
    from logos_analysis.twin import synthetic_outcomes
    from tests.helpers import experiment

    chain = [
        Transform(kind="reverse", variables=["sat"], into="sat_reversed"),
        Transform(kind="zscore", variables=["sat_reversed"], into="sat_score"),
    ]
    program = experiment(
        family="linear_regression",
        outcome=["sat_score"],
        covariates=["age"],
        reference_level="control",
        transforms=chain,
    )
    sources = outcome_sources(program)
    assert sources == ["sat"]
    # positive control: an outcome no transform makes is its own source
    assert outcome_sources(experiment(outcome=["passed"])) == ["passed"]

    answer = relations(source(), BLIND_ARGS)
    answer = synthetic_outcomes(answer, sources, OUTCOME_DICTIONARY, OUTCOME_CHECKS)
    assert answer["synthetic"] == ["sat"]
    card = twin_card(answer, OUTCOME_DICTIONARY, MIN_CELL)
    frame = draw_twin(answer, card, 4_000, 11)
    assert numbers(frame, "sat").between(0, 10).all()
    assert "not_computed" not in golden(program, card, frame, 11)["estimate"]
