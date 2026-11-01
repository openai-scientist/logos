import numpy as np
import pytest

from logos_execution.data.subgroups import (
    Fit,
    interaction_scan,
    movable_share,
    subgroup_scan,
    unit_codes,
    unit_column,
    unit_order,
)
from tests.data.builders import clustered, program, survey, survey_card

MIN_CELL = 5


def _scan(frame, modifiers=("site",), permutations=100, seed=1, max_failed_share=0.2, **changes):
    this = program(covariates=["age"], **changes)
    keep = np.ones(len(frame), dtype=bool)
    return subgroup_scan(
        this,
        survey_card(),
        frame,
        keep,
        list(modifiers),
        MIN_CELL,
        permutations,
        seed,
        max_failed_share=max_failed_share,
    )


def test_a_planted_interaction_in_one_level_is_found():
    entry = _scan(survey(n=3000, interaction=("s", 0.8), seed=4))
    assert entry["procedure"] == "subgroup_scan"
    assert entry["surprise"] is True
    assert entry["signal"] > entry["noise_bar"]
    best = entry["best_cell"]
    assert (best["modifier"], best["level"]) == ("site", "s")
    assert best["interaction"] == pytest.approx(0.8, abs=0.25)
    assert entry["arguments"]["modifiers"] == ["site"]
    assert entry["arguments"]["permutations"] == 100
    assert entry["rows_used"] == 3000
    assert entry["levels_tried"] == 3


def test_pure_noise_is_rarely_a_surprise():
    surprises = sum(
        _scan(survey(n=400, seed=seed), permutations=50, seed=seed)["surprise"]
        for seed in range(50)
    )
    assert surprises <= 5


def test_a_level_without_enough_rows_in_each_arm_is_not_tried():
    frame = survey(n=600, seed=2)
    frame["site"] = "n"
    frame.loc[frame["group"] == "b", "site"] = "s"  # no level has both arms
    entry = _scan(frame)
    assert entry["levels_tried"] == 0
    assert entry["signal"] is None
    assert entry["surprise"] is False
    assert "min_cell" in entry["note"]


def test_a_family_that_is_not_linear_is_refused():
    entry = _scan(survey(n=300), family="logistic_regression", event_level="x")
    assert "logistic_regression" in entry["refused"]


@pytest.mark.parametrize(
    ("modifier", "word"),
    [("group", "exposure"), ("y", "outcome"), ("age", "number"), ("nope", "not a variable")],
)
def test_a_modifier_that_cannot_be_scanned_is_refused_by_name(modifier, word):
    entry = _scan(survey(n=300), modifiers=(modifier,))
    assert modifier in entry["refused"]
    assert word in entry["refused"]


def test_a_population_filter_column_is_refused_by_name():
    entry = _scan(survey(n=300), population=[{"variable": "site", "levels": ["n", "s"]}])
    assert "site" in entry["refused"]
    assert "population filter" in entry["refused"]


def _reference_z(x, y, column, units):
    """The coefficient and its z by the dense cluster-robust sandwich (CR1), written out."""
    n, k = x.shape
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((k, k))
    for unit in np.unique(units):
        score = x[units == unit].T @ residual[units == unit]
        meat += np.outer(score, score)
    count = len(np.unique(units))
    factor = count / (count - 1) * (n - 1) / (n - k)
    se = np.sqrt(factor * (bread @ meat @ bread)[column, column])
    return beta[column], beta[column] / se


def test_a_fit_by_units_matches_the_dense_cluster_robust_sandwich():
    rng = np.random.default_rng(3)
    units = np.repeat(np.arange(12), [5, 9, 7, 6, 8, 10, 5, 6, 7, 9, 8, 5])
    n = len(units)
    arm = rng.integers(0, 2, 12)[units].astype(float)
    inside = rng.integers(0, 2, 12)[units].astype(float)
    x = np.column_stack([np.ones(n), arm, inside, arm * inside, rng.normal(size=n)])
    y = rng.normal(size=12)[units] + rng.normal(size=n)
    fit = Fit(x, 3, units)
    coefficient, z = fit.interaction(y)
    expected_coefficient, expected_z = _reference_z(x, y, 3, units)
    assert coefficient == pytest.approx(expected_coefficient, rel=1e-9)
    assert z == pytest.approx(expected_z, rel=1e-9)
    assert fit.df == 11
    # without units the fit keeps its HC3 standard error and the rows' degrees of freedom
    assert Fit(x, 3).df == n - 5
    assert Fit(x, 3).interaction(y)[1] != pytest.approx(z, rel=1e-3)


def test_a_permutation_by_units_moves_whole_units_of_the_same_size():
    units = np.repeat(np.arange(6), [3, 3, 3, 3, 2, 4])
    values = np.arange(len(units))
    moved = unit_order(units, np.random.default_rng(1))
    assert sorted(moved) == list(range(len(units)))
    for unit in range(6):
        rows = np.flatnonzero(units == unit)
        taken = moved[rows]
        assert list(taken) == list(range(taken[0], taken[0] + len(rows)))  # a unit in its order
        assert len(set(units[taken])) == 1 and len(taken) == len(rows)
    assert (moved[units >= 4] == values[units >= 4]).all()  # sizes 2 and 4 have no partner
    draws = [unit_order(units, np.random.default_rng(seed)) for seed in range(10)]
    assert any((draw[units < 4] != values[units < 4]).any() for draw in draws)
    assert movable_share(units) == pytest.approx(12 / 18)


def test_the_unit_column_is_an_id_column_whose_values_repeat():
    frame = clustered(1)
    assert unit_column(frame) == "school_id"
    assert unit_column(frame.assign(school_id=np.arange(len(frame)))) is None
    assert unit_column(frame.drop(columns="school_id")) is None
    found = unit_codes(frame, frame.index[:25])
    assert found is not None and found[0] == "school_id"
    assert list(found[1]) == [0] * 10 + [1] * 10 + [2] * 5
    assert unit_codes(frame, frame.index[::10]) is None  # one row of each unit


def test_a_table_without_a_repeated_unit_gives_the_same_scan():
    frame = survey(n=600, interaction=("s", 0.6), seed=5)
    plain = _scan(frame)
    with_id = _scan(frame.assign(row_id=np.arange(len(frame))))
    assert with_id == plain
    assert "units" not in plain


def test_a_scan_of_repeated_units_names_them_and_clusters_the_cells():
    frame = clustered(2)
    entry = _scan(frame, permutations=20, seed=2)
    assert entry["units"] == {"column": "school_id", "n_units": 40, "movable_share": 1.0}
    keep = np.ones(len(frame), dtype=bool)
    program_ = program(covariates=["age"])
    scan = interaction_scan(program_, survey_card(), frame, keep, "site", MIN_CELL, 2)
    assert scan.unit_column == "school_id"
    assert all(cell.df == 39 for cell in scan.cells)


def test_pure_cluster_noise_is_rarely_a_surprise():
    surprises = sum(
        _scan(clustered(seed), permutations=50, seed=seed)["surprise"] for seed in range(60)
    )
    assert surprises <= 9


def test_a_planted_interaction_between_clusters_is_still_found():
    frame = clustered(4, clusters=80, icc=0.1)
    frame["y"] += 1.5 * ((frame["group"] == "b") & (frame["site"] == "s"))
    entry = _scan(frame, permutations=50, seed=4)
    assert entry["surprise"] is True
    assert (entry["best_cell"]["modifier"], entry["best_cell"]["level"]) == ("site", "s")


def _failing_every(period, monkeypatch):
    """Make every ``period``-th permuted fit give no z; the others are unchanged."""
    real, calls = Fit.permuted_z, {"n": 0}

    def sometimes(self, y):
        calls["n"] += 1
        return None if calls["n"] % period == 0 else real(self, y)

    monkeypatch.setattr(Fit, "permuted_z", sometimes)


def test_a_permuted_fit_without_a_z_is_none_and_an_observed_one_stays_zero():
    x = np.column_stack([np.ones(20), np.arange(20) % 2, np.arange(20) % 3])
    fit = Fit(x, 1)
    assert fit.permuted_z(np.zeros(20)) is None
    assert fit.interaction(np.zeros(20)) == (0.0, 0.0)
    assert fit.permuted_z(np.arange(20, dtype=float) ** 2) is not None


def test_failed_permuted_fits_are_counted_apart(monkeypatch):
    _failing_every(4, monkeypatch)
    entry = _scan(survey(n=3000, interaction=("s", 0.8), seed=4), max_failed_share=0.3)
    counted = entry["permutation_fits"]
    assert counted["of"] == 100 * entry["levels_tried"]
    assert counted["failed"] == counted["of"] // 4
    assert counted["share"] == pytest.approx(0.25)
    assert entry["surprise"] is True and "gaps" not in entry


def test_a_share_of_failed_fits_above_the_setting_gives_no_candidate_and_a_gap(monkeypatch):
    _failing_every(4, monkeypatch)
    entry = _scan(survey(n=3000, interaction=("s", 0.8), seed=4), max_failed_share=0.2)
    assert entry["signal"] > entry["noise_bar"]  # the same scan is a surprise with fits to spare
    assert entry["surprise"] is False
    [gap] = entry["gaps"]
    assert "75 of 300" in gap and "no candidate" in gap


def test_a_scan_without_failed_fits_reports_none():
    entry = _scan(survey(n=600, seed=2))
    assert entry["permutation_fits"]["failed"] == 0
    assert "gaps" not in entry
