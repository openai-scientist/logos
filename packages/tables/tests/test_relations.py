import json

import numpy as np
import pandas as pd
import pytest

from logos_tables import relations as module
from logos_tables.relations import (
    MIN_QUANTILE_ROWS,
    TOO_FEW_ROWS,
    RelationsArgs,
    _correlation,
    relations,
)
from logos_tables.split import EXPLORATION, PART_NAMES, split_labels


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    """Lets the small hand-checked tables below release quantiles; the tests of the threshold
    put its real value back."""
    monkeypatch.setattr(module, "MIN_QUANTILE_ROWS", 1)


@pytest.fixture
def real_threshold(monkeypatch):
    monkeypatch.setattr(module, "MIN_QUANTILE_ROWS", MIN_QUANTILE_ROWS)


def num(name):
    return {"name": name, "kind": "numeric"}


def cat(name, levels=()):
    return {"name": name, "kind": "categorical", "levels": list(levels)}


def args(columns, **more):
    return {"columns": columns, "min_cell": 3, "max_levels": 5, **more}


def test_a_numeric_column_leaves_99_quantiles_a_mean_and_no_extreme():
    frame = pd.DataFrame({"x": [str(v) for v in range(1, 201)]})
    out = relations(frame, args([num("x")]))
    column = out["columns"]["x"]
    assert out["n"] == out["complete"] == 200
    assert column["quantiles"]["levels"][0] == 0.01 and column["quantiles"]["levels"][-1] == 0.99
    values = column["quantiles"]["values"]
    assert len(values) == 99 and values == sorted(values)
    assert values[0] > 1 and values[-1] < 200  # neither the smallest nor the largest value
    assert column["mean"] == 100 and column["integer"] is True
    assert column["n_missing"] == 0
    assert "min" not in column and "max" not in column


def test_a_level_under_min_cell_is_merged_and_has_no_label():
    frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 4 + ["rare"] * 2 + ["scarce"] * 2})
    out = relations(frame, args([cat("g")]))
    column = out["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 6}, {"label": "b", "count": 4}]
    assert column["merged"] == {"levels": 2, "count": 4}
    assert "rare" not in json.dumps(out) and "scarce" not in json.dumps(out)


def test_spearman_matches_a_hand_computed_value_and_keeps_its_sign():
    # ranks differ by -1, 1, -1, 1, 0: rho = 1 - 6 * 4 / (5 * 24) = 0.8
    frame = pd.DataFrame(
        {"a": [1, 2, 3, 4, 5], "b": [2, 1, 4, 3, 5], "c": [5, 4, 3, 2, 1], "d": [1, 1, 1, 1, 1]}
    ).astype(str)
    cols = [num("a"), num("b"), num("c"), num("d")]
    out = relations(frame, args(cols, related=["a", "b", "c"]))
    corr = out["correlation"]
    assert corr["columns"] == ["a", "b", "c"] and corr["method"] == "spearman"
    assert corr["matrix"][0] == [1.0, 0.8, -1.0]
    assert corr["matrix"][1][0] == 0.8 and corr["matrix"][2][0] == -1.0
    assert corr["matrix"][1][2] == -0.8 and corr["n_min"] == 5
    constant = relations(frame, args(cols, related=["a", "d"]))["correlation"]["matrix"]
    assert constant == [[1.0, None], [None, 1.0]]


def test_a_pair_with_fewer_rows_than_min_cell_has_no_correlation():
    both = pd.Series([1.0, 2.0, 3.0, None])
    coded = {"a": both, "b": both[::-1].reset_index(drop=True), "c": pd.Series([1.0, 2, 3, 4])}
    a = RelationsArgs(columns=[], min_cell=4, max_levels=2)
    matrix = _correlation(coded, ["a", "c"], a)["matrix"]
    assert matrix == [[1.0, None], [None, 1.0]]  # 3 shared rows < 4
    assert _correlation(coded, ["a", "c"], a)["n_min"] == 3
    low = RelationsArgs(columns=[], min_cell=3, max_levels=2)
    assert _correlation(coded, ["a", "c"], low)["matrix"] == [[1.0, 1.0], [1.0, 1.0]]


def test_a_population_or_complete_set_under_min_cell_answers_the_fixed_error():
    frame = pd.DataFrame({"x": range(10), "g": ["a"] * 2 + ["b"] * 8})
    small = {"population": [{"variable": "g", "levels": ["a"]}]}
    assert relations(frame, args([num("x")]) | small) == {"error": TOO_FEW_ROWS}
    sparse = pd.DataFrame({"x": ["1", "2"] + [None] * 8, "y": [None] * 8 + ["1", "2"]})
    assert relations(sparse, args([num("x"), num("y")])) == {"error": TOO_FEW_ROWS}


def test_a_group_of_two_among_seven_rows_cannot_be_recovered_from_n():
    frame = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 2 + ["c"] * 2})
    column = relations(frame, args([cat("g")]))["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 3}]
    assert column["merged"] == {"levels": 2, "count": 4}
    assert 2 not in {column["merged"]["count"], *(x["count"] for x in column["levels"])}


def test_at_the_threshold_the_minimum_cannot_be_solved_from_the_quantiles_and_the_mean(
    real_threshold,
):
    n = MIN_QUANTILE_ROWS
    values = 100 + np.random.default_rng(3).normal(size=n)
    column = relations(pd.DataFrame({"x": values.astype(str)}), args([num("x")]))["columns"]["x"]
    assert column["mean"] == float(f"{values.mean():.3g}")
    rows = []
    for level in column["quantiles"]["levels"]:
        position = level * (n - 1)
        low = int(position)
        row = np.zeros(n)
        row[low], row[low + 1] = 1 - (position - low), position - low
        rows.append(row)
    rows.append(np.full(n, 1 / n))
    released = [*column["quantiles"]["values"], column["mean"]]
    solved = np.linalg.lstsq(np.array(rows), np.array(released), rcond=None)[0]
    assert abs(solved.min() - values.min()) > 0.01


def test_under_the_threshold_the_quantiles_rest_on_block_means_and_hide_single_values(
    real_threshold,
):
    values = 60 + 8 * np.random.default_rng(5).normal(size=64)
    values.sort()
    moved = values.copy()
    moved[0] -= 1.0  # the smallest value moves, its block keeps its sum and its rows
    moved[1] += 1.0
    asked = args([num("x")], min_cell=5)
    first = relations(pd.DataFrame({"x": values.astype(str)}), asked)["columns"]["x"]
    second = relations(pd.DataFrame({"x": moved.astype(str)}), asked)["columns"]["x"]
    assert first["blocks"] == 12 and len(first["quantiles"]["values"]) == 99
    assert first["quantiles"] == second["quantiles"] and first["mean"] == second["mean"]
    assert first["quantiles"]["values"][0] == pytest.approx(values[:5].mean(), abs=1e-6)
    # positive control: the quantiles of the values themselves would show the move
    levels = first["quantiles"]["levels"]
    assert np.quantile(values, levels)[0] != np.quantile(moved, levels)[0]
    few = relations(pd.DataFrame({"x": values[:9].astype(str)}), asked)
    assert few == {"error": module.TOO_FEW_VALUES}


SHA = "ab" * 32
FRACTIONS = {"exploration": 0.2, "confirmation": 0.6, "reserve": 0.2}


def parts_frame(n=2000):
    """A column whose cell tells the part of the split its row belongs to."""
    labels = split_labels(n, SHA, FRACTIONS)
    names = np.array([PART_NAMES[c] for c in labels], dtype=object)
    return pd.DataFrame({"part": names, "x": np.arange(n).astype(str)}), labels


def rows(*parts):
    return {"seed_sha256": SHA, "fractions": FRACTIONS, "parts": list(parts)}


def test_rows_name_only_the_parts_of_the_split():
    frame, _ = parts_frame()
    with pytest.raises(ValueError):
        relations(frame, {**args([num("x")]), "rows": rows("everything")})


def test_rows_of_a_split_by_unit_keep_every_unit_in_one_part():
    n = 2000
    frame = pd.DataFrame({"id": np.repeat(np.arange(n // 2), 2), "x": np.arange(n).astype(str)})
    labels = split_labels(n, SHA, FRACTIONS, frame["id"])
    asked = args([num("x")], min_cell=2)
    by_row = relations(frame, {**asked, "rows": rows("exploration")})  # no unit: the row draw
    kept = relations(frame, {**asked, "rows": {**rows("exploration"), "unit_column": "id"}})
    assert kept["n"] == int((labels == EXPLORATION).sum())
    assert kept["n"] != by_row["n"]  # positive control: the unit changes which rows are read
    with pytest.raises(ValueError, match="by unit"):
        relations(frame, {**asked, "rows": {**rows("exploration"), "unit_column": "school"}})


def _fit_frame(n=600, seed=3):
    rng = np.random.default_rng(seed)
    group = rng.choice(list("abcdef"), size=n)
    means = {"a": 3.0, "b": -3.0, "c": 2.5, "d": -2.5, "e": 1.5, "f": -1.5}
    z = rng.normal(size=n)
    x = np.array([means[g] for g in group]) + 0.8 * z + rng.normal(size=n)
    y = 2.0 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x, "g": group, "z": z, "y": y})


def _fit_args(covariates, **more):
    columns = [num("x"), cat("g"), num("z")]
    return args(
        columns,
        related=["x", "g", "z"],
        exposure_fit={"exposure": "x", "covariates": covariates},
        **more,
    )


def test_the_exposure_r2_on_a_dummied_covariate_is_the_share_of_variance_between_its_levels():
    frame = _fit_frame()
    out = relations(frame, _fit_args(["g"]))["exposure_r2"]
    x = frame["x"]
    between = frame.groupby("g")["x"].transform("mean")
    eta2 = float(((between - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())
    assert out["exposure"] == "x" and out["n"] == len(frame)
    assert out["r2"] == pytest.approx(eta2, abs=1e-5)
    assert 1 / (1 - out["r2"]) > 4  # strong: the planted levels explain most of x
    # positive control: the rank matrix the twin copies sees far less of it
    rank = relations(frame, _fit_args(["g"]))["correlation"]["matrix"][0][1]
    assert abs(rank) < 0.5


def test_the_exposure_r2_of_two_uncorrelated_numeric_covariates_adds_their_squared_correlations():
    rng = np.random.default_rng(8)
    n = 2000
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    b = b - np.polyval(np.polyfit(a, b, 1), a)  # exactly uncorrelated with a
    x = 0.6 * a + 0.5 * b + rng.normal(scale=0.4, size=n)
    frame = pd.DataFrame({"x": x, "a": a, "b": b})
    columns = [num("x"), num("a"), num("b")]
    fit = {"exposure": "x", "covariates": ["a", "b"]}
    out = relations(frame, args(columns, related=["x", "a", "b"], exposure_fit=fit))
    expected = np.corrcoef(x, a)[0, 1] ** 2 + np.corrcoef(x, b)[0, 1] ** 2
    assert out["exposure_r2"]["r2"] == pytest.approx(expected, abs=1e-5)
