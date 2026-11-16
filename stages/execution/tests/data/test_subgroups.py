import numpy as np
import pytest
from logos_contract.artifacts import ProjectViews, SurveyDesign, TriedCount
from logos_contract.handoff_dataset import NO_TIMELINE, TIME_TIERS, Claim, Timeline

from logos_execution.data.candidates import confirm
from logos_execution.data.subgroups import (
    NOISE_QUANTILE,
    Fit,
    bar_quantile,
    interaction_scan,
    modifier_timing,
    movable_share,
    prior_tests,
    subgroup_scan,
    unit_codes,
    unit_column,
    unit_order,
)
from tests.data.builders import card, clustered, program, survey, survey_card, variable

MIN_CELL = 5


def _scan(
    frame,
    modifiers=("site",),
    permutations=100,
    seed=1,
    max_failed_share=0.2,
    timeline=NO_TIMELINE,
    prior_scans=0,
    **changes,
):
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
        timeline=timeline,
        prior_scans=prior_scans,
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


def _placed(axes):
    """A timeline with each named tier confirmed; ``unknown`` leaves the column without a tier."""
    return Timeline(
        tiers=list(TIME_TIERS),
        columns={
            column: Claim(value=tier, source="codebook", status="confirmed")
            if tier != "unknown"
            else Claim(source="code", status="unknown")
            for column, tier in (axes or {}).items()
        },
    )


def _timed(axes, **changes):
    return _scan(survey(n=300), timeline=_placed(axes), **changes)


@pytest.mark.parametrize(
    "axes",
    [
        {"group": "before", "site": "after"},
        {"group": "before", "site": "concurrent"},
        {"group": "concurrent", "site": "after"},
        {"group": "concurrent", "site": "concurrent"},
        {"group": "after", "site": "concurrent"},
    ],
)
def test_a_modifier_an_exposure_may_have_changed_is_refused_and_the_refusal_says_why(axes):
    entry = _timed(axes)
    assert "site is measured after the exposure" in entry["refused"]
    assert "may have changed it" in entry["refused"]
    assert "dictionary says site" in entry["refused"]


@pytest.mark.parametrize(
    ("axes", "timing"),
    [
        ({"group": "concurrent", "site": "before"}, "before"),
        ({"group": "before", "site": "before"}, "before"),
        ({"group": "after", "site": "before"}, "before"),
        ({"group": "before", "site": "unknown"}, "unknown"),
        ({"group": "before"}, "unknown"),
        ({}, "unknown"),
        (None, "unknown"),
    ],
)
def test_a_modifier_no_exposure_could_have_changed_is_scanned_and_its_timing_is_recorded(
    axes, timing
):
    entry = _timed(axes)
    assert "refused" not in entry
    assert entry["timing"] == {"site": timing}


@pytest.mark.parametrize("tier", ["concurrent", "after"])
def test_a_proposed_later_tier_bars_a_modifier_and_a_proposed_first_tier_lets_none_in(tier):
    def proposed(value):
        return Timeline(
            tiers=list(TIME_TIERS),
            columns={"site": Claim(value=value, source="model", status="proposed")},
        )

    barred = _scan(survey(n=300), timeline=proposed(tier))
    assert "site is measured after the exposure" in barred["refused"]
    assert "proposes, and nobody has confirmed" in barred["refused"]
    # positive control: a proposal of the first tier permits nothing, so the order stays unknown
    assert modifier_timing(program(), proposed("before"), "site")[0] == "unknown"


def test_the_time_of_a_derived_exposure_is_that_of_the_columns_it_was_made_from():
    transform = {"kind": "binarize", "variables": ["group"], "levels": ["b"], "into": "high"}
    changes = {"exposure": ["high"], "transforms": [transform]}
    refused = _timed({"group": "before", "site": "after"}, **changes)
    assert "site is measured after the exposure" in refused["refused"]
    # the derived column has no dictionary row: the rows of its sources decide
    this = program(**changes)
    placed = _placed({"group": "after", "site": "before"})
    assert modifier_timing(this, placed, "site")[0] == "before"


CLUSTERS, STRATA = 60, 3


def _designed_card():
    base = survey_card()
    return card(
        *base.variables,
        variable("wt", 4, "scale"),
        variable("psu", 5, "nominal"),
        variable("stratum", 6, "nominal"),
    ).model_copy(update={"design": SurveyDesign(weight="wt", cluster="psu", strata="stratum")})


def _designed(n=3000, **kwargs):
    """A table of CLUSTERS clusters nested in STRATA strata, with unequal weights."""
    frame = survey(n=n, **kwargs)
    rows = np.arange(n)
    frame["psu"] = (rows % CLUSTERS).astype(str)
    frame["stratum"] = (rows % CLUSTERS % STRATA).astype(str)
    frame["wt"] = 1 + (rows % 4) * 0.5
    return frame


def _designed_scan(frame, keep=None, **changes):
    keep = np.ones(len(frame), dtype=bool) if keep is None else keep
    this = program(covariates=["age"], **changes)
    return interaction_scan(this, _designed_card(), frame, keep, "site", MIN_CELL, 1)


def test_a_scan_under_a_design_estimates_with_the_design_and_has_no_noise_bar():
    frame = _designed(interaction=("s", 0.8), seed=4)
    entry = subgroup_scan(
        program(covariates=["age"]),
        _designed_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        ["site"],
        MIN_CELL,
        100,
        1,
        max_failed_share=0.2,
    )
    assert entry["noise_bar"] is None
    assert entry["surprise"] is False
    assert entry["signal"] > 3
    assert (entry["best_cell"]["modifier"], entry["best_cell"]["level"]) == ("site", "s")
    assert "survey design" in entry["gaps"][0]
    assert "units" not in entry
    assert "permutation_fits" not in entry


def test_the_cells_of_a_design_have_the_degrees_of_freedom_of_its_clusters_and_strata():
    frame = _designed()
    scan = _designed_scan(frame)
    assert scan.designed
    # x holds an intercept, group, the level indicator, their product and age
    assert {cell.df for cell in scan.cells} == {CLUSTERS - STRATA + 1 - 5}
    plain = interaction_scan(
        program(covariates=["age"]), survey_card(), frame, np.ones(len(frame), bool), "site", 5, 1
    )
    assert not plain.designed
    assert {cell.df for cell in plain.cells} != {cell.df for cell in scan.cells}


def test_a_part_keeps_the_clusters_of_the_other_rows_in_the_variance_and_not_in_the_degrees():
    frame = _designed()
    # the rows of the clusters 0 to 29 are outside the part; no stratum is left with one cluster
    keep = frame["psu"].astype(int).to_numpy() >= 30
    scan = _designed_scan(frame, keep)
    assert {cell.df for cell in scan.cells} == {30 - STRATA + 1 - 5}
    whole = _designed_scan(frame)
    assert [c.estimate for c in scan.cells] != [c.estimate for c in whole.cells]


def test_a_part_that_leaves_one_cluster_in_a_stratum_still_gives_cells():
    frame = _designed()
    # stratum 0 keeps the cluster 0 only; the other strata keep all their clusters
    psu = frame["psu"].astype(int).to_numpy()
    keep = (psu % STRATA != 0) | (psu == 0)
    scan = _designed_scan(frame, keep)
    assert scan.cells
    assert {cell.df for cell in scan.cells} == {(40 + 1) - STRATA + 1 - 5}


def test_a_design_scan_agrees_with_the_weighted_fit_of_the_cell():
    frame = _designed(interaction=("s", 0.8), seed=4)
    scan = _designed_scan(frame)
    cell = next(c for c in scan.cells if c.level == "s")
    group = (frame["group"] != "a").to_numpy(float)
    inside = (frame["site"] == "s").to_numpy(float)
    x = np.column_stack([np.ones(len(frame)), group, inside, group * inside, frame["age"]])
    w = frame["wt"].to_numpy()
    beta = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * frame["y"].to_numpy()))
    assert cell.estimate == pytest.approx(beta[3])


def test_a_candidate_is_tested_on_the_reserve_rows_with_the_design():
    frame = _designed(n=6000, interaction=("s", 0.8), seed=7)
    keep = np.zeros(len(frame), dtype=bool)
    keep[3000:] = True
    this = {
        "id": "C-s",
        "program": program(covariates=["age"]),
        "card": _designed_card(),
        "modifier": "site",
        "level": "s",
        "estimate": 0.8,
    }
    found = confirm([this], frame, keep, 0.05, 1, 3)[0]
    scan = _designed_scan(frame, keep)
    assert found["tier"] == "reserve"
    assert scan.cells and scan.designed


SNAPSHOT, DIGEST = "a" * 64, "b" * 64


def _views(*tried, snapshot=SNAPSHOT):
    return ProjectViews(
        run_id="run2",
        snapshot_sha256=snapshot,
        tried=[TriedCount(snapshot_sha256=s, rows=r, procedure=p, count=c) for s, r, p, c in tried],
    )


def test_the_count_of_earlier_scans_comes_from_the_views_for_the_same_snapshot_and_rows_only():
    views = _views(
        (SNAPSHOT, DIGEST, "subgroup_scan", 2),
        (SNAPSHOT, DIGEST, "subgroup_scan", 1),
        (SNAPSHOT, "c" * 64, "subgroup_scan", 7),  # other rows
        ("d" * 64, DIGEST, "subgroup_scan", 7),  # other snapshot
        (SNAPSHOT, DIGEST, "reserve", 9),  # other procedure
    )

    assert prior_tests(views, "subgroup_scan", DIGEST) == 3
    assert prior_tests(views, "reserve", DIGEST) == 9
    assert prior_tests(views, "subgroup_scan", None) == 0
    assert prior_tests(None, "subgroup_scan", DIGEST) == 0
    assert (
        prior_tests(
            _views((SNAPSHOT, DIGEST, "subgroup_scan", 4), snapshot=None), "subgroup_scan", DIGEST
        )
        == 0
    )


def test_a_first_scan_keeps_the_exact_bar_and_entry_it_always_had():
    frame = survey(n=3000, interaction=("s", 0.8), seed=4)

    first = _scan(frame)
    explicit = _scan(frame, prior_scans=0)

    assert explicit == first
    assert "prior_scans" not in first and "bar_quantile" not in first
    assert bar_quantile(0) == NOISE_QUANTILE == 0.95


def test_the_same_scan_in_a_later_run_meets_a_higher_bar():
    frame = survey(n=3000, interaction=("s", 0.8), seed=4)

    run_one = _scan(frame)
    run_two = _scan(frame, prior_scans=ctx_count(_views((SNAPSHOT, DIGEST, "subgroup_scan", 4))))

    assert run_two["signal"] == run_one["signal"]  # the same data and the same cell
    assert run_two["noise_bar"] > run_one["noise_bar"]
    assert run_two["prior_scans"] == 4
    assert run_two["bar_quantile"] == pytest.approx(1 - 0.05 / 5)


def ctx_count(views):
    return prior_tests(views, "subgroup_scan", DIGEST)


def test_the_bar_quantile_grows_with_the_scans_of_earlier_runs_and_stays_below_one():
    levels = [bar_quantile(n) for n in range(0, 6)]

    assert levels == sorted(levels) and len(set(levels)) == len(levels) and levels[-1] < 1


def test_a_scan_under_a_design_has_no_bar_whatever_earlier_runs_did():
    frame = _designed(interaction=("s", 0.8), seed=4)

    entry = subgroup_scan(
        program(covariates=["age"]),
        _designed_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        ["site"],
        MIN_CELL,
        100,
        1,
        max_failed_share=0.2,
        prior_scans=5,
    )

    assert entry["noise_bar"] is None and entry["surprise"] is False
    assert "prior_scans" not in entry and "survey design" in entry["gaps"][0]
