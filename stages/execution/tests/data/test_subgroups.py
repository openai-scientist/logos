import numpy as np
import pytest
from logos_contract.artifacts import SurveyDesign
from logos_contract.handoff_dataset import NO_TIMELINE

from logos_execution.data.subgroups import Fit, interaction_scan, subgroup_scan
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


def test_a_modifier_that_is_a_common_cause_with_no_interaction_is_no_surprise():
    """Planted truth: the site sets both the group and the outcome, the group does nothing and
    its effect differs in no site."""
    rng = np.random.default_rng(7)
    n = 3000
    frame = survey(n=n, seed=7)
    score = frame["site"].map({"n": 0.0, "s": 1.0, "e": 2.0}).to_numpy()
    frame["group"] = np.where(rng.random(n) < 0.15 + 0.35 * score, "b", "a")
    frame["y"] = (2.0 * score + 0.1 * frame["age"] + rng.normal(0, 1, n)).round(4)
    entry = _scan(frame)
    assert entry["surprise"] is False


def test_pure_noise_is_rarely_a_surprise():
    surprises = sum(
        _scan(survey(n=400, seed=seed), permutations=50, seed=seed)["surprise"]
        for seed in range(50)
    )
    assert surprises <= 5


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


def test_a_design_scan_agrees_with_the_weighted_fit_of_the_cell():
    frame = _designed(interaction=("s", 0.8), seed=4)
    scan = _designed_scan(frame)
    cell = next(c for c in scan.cells if c.level == "s")
    group = (frame["group"] != "a").to_numpy(float)
    inside = (frame["site"] == "s").to_numpy(float)
    # the model of a cell: the level, its interaction, and the mean of each other level
    other = (frame["site"] == "n").to_numpy(float)
    x = np.column_stack([np.ones(len(frame)), group, inside, group * inside, frame["age"], other])
    w = frame["wt"].to_numpy()
    beta = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * frame["y"].to_numpy()))
    assert cell.estimate == pytest.approx(beta[3])
