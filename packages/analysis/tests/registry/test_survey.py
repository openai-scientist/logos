"""The survey estimator against R (``survey_reference.R``) and its failure paths.

Every family under every design (weight only; weight and cluster; weight, cluster and strata)
is compared with ``svyglm`` on ``svydesign`` to 1e-6 relative: the estimate, both intervals,
the p-value and the residual degrees of freedom."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment

from logos_analysis.registry import Analysis, Design, NotComputedError, estimate
from logos_analysis.registry.survey import DomainDesign

FIXTURES = Path(__file__).parent.parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "survey_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "survey_reference.csv", dtype=str, keep_default_na=False)
FAMILIES = list(REFERENCE["specs"])
DESIGNS = ["weight", "weight_cluster", "weight_cluster_strata"]
METRIC = {
    "mean_difference": "mean_difference",
    "two_proportion": "difference_of_proportions",
    "linear_regression": "linear_coefficient",
    "logistic_regression": "log_odds_ratio",
}


def _row(spec: dict, **changes) -> IndexedExperiment:
    fields = {
        "experiment_id": "A1", "type": "analysis", "hypothesis_ids": ["H1"], "datasets": ["D1"],
        "baselines": [], "metrics": [], "controls": [], "plan_section": "## A1",
        "family": spec["family"], "exposure": [spec["exposure"]], "outcome": [spec["outcome"]],
        "covariates": spec["covariates"],
        "reference_level": spec.get("reference_level"), "event_level": spec.get("event_level"),
        **changes,
    }  # fmt: skip
    return IndexedExperiment(**fields)


def _design(kind: str) -> Design:
    n = len(DATA)
    weight = DATA["w"].astype(float).to_numpy()
    cluster = DATA["psu"].to_numpy() if kind != "weight" else np.arange(n).astype(str)
    strata = DATA["stratum"].to_numpy() if kind == "weight_cluster_strata" else np.full(n, "")
    return Design(weight=weight, cluster=cluster, strata=strata)


def _analysis(name: str, kind: str) -> Analysis:
    spec = REFERENCE["specs"][name]
    variables = [spec["outcome"], spec["exposure"], *spec["covariates"]]
    frame = pd.DataFrame(
        {
            column: DATA[column].astype(float) if column in spec["numeric"] else DATA[column]
            for column in variables
        }
    )
    levels = {column: list(order) for column, order in spec.get("levels", {}).items()}
    return Analysis(row=_row(spec), frame=frame, levels=levels, seed=1, design=_design(kind))


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "survey_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest


@pytest.mark.parametrize("kind", DESIGNS)
@pytest.mark.parametrize("name", FAMILIES)
def test_estimate_matches_r(name, kind):
    expected = REFERENCE["expected"][name][kind]
    result = estimate(_analysis(name, kind))
    assert result.metric == METRIC[name]
    assert result.value == pytest.approx(expected["estimate"], rel=1e-6)
    for field in ("ci_low", "ci_high", "ci90_low", "ci90_high", "p_value"):
        assert getattr(result, field) == pytest.approx(expected[field], rel=1e-6), field
    assert result.residual_df == expected["df"]
    assert result.n_used == expected["n_used"]


def _domain_analysis(name: str, kind: str) -> Analysis:
    """The rows with ``dom`` = 1, with the design rows outside the domain kept in the design."""
    inside = (DATA["dom"].astype(int) == 1).to_numpy()
    whole = _analysis(name, kind)
    design = whole.design
    return Analysis(
        row=whole.row,
        frame=whole.frame.loc[inside].reset_index(drop=True),
        levels=whole.levels,
        seed=1,
        design=DomainDesign(
            weight=design.weight[inside],
            cluster=design.cluster[inside],
            strata=design.strata[inside],
            outside_cluster=design.cluster[~inside],
            outside_strata=design.strata[~inside],
        ),
    )


@pytest.mark.parametrize("kind", DESIGNS)
@pytest.mark.parametrize("name", FAMILIES)
def test_a_domain_estimate_matches_r_subset(name, kind):
    expected = REFERENCE["domain_expected"][name][kind]
    result = estimate(_domain_analysis(name, kind))
    assert result.value == pytest.approx(expected["estimate"], rel=1e-6)
    for field in ("ci_low", "ci_high", "ci90_low", "ci90_high", "p_value"):
        assert getattr(result, field) == pytest.approx(expected[field], rel=1e-6), field
    assert result.residual_df == expected["df"]
    assert result.n_used == expected["n_used"]


def test_the_domain_fixture_has_clusters_without_a_domain_row():
    inside = DATA["dom"].astype(int) == 1
    clusters = DATA["stratum"] + "/" + DATA["psu"]
    assert clusters.nunique() > clusters[inside].nunique()


def test_a_stratum_left_with_one_cluster_in_the_domain_still_computes():
    # the same rows as a deleted subset would give design_invalid for
    analysis = _domain_analysis("linear_regression", "weight_cluster_strata")
    strata = np.asarray(analysis.design.strata)
    cluster = np.asarray(analysis.design.cluster)
    keep = (strata != "1") | (cluster == "1")
    thinned = Analysis(
        row=analysis.row,
        frame=analysis.frame.loc[keep].reset_index(drop=True),
        levels=analysis.levels,
        seed=1,
        design=DomainDesign(
            weight=analysis.design.weight[keep],
            cluster=cluster[keep],
            strata=strata[keep],
            outside_cluster=np.concatenate([analysis.design.outside_cluster, cluster[~keep]]),
            outside_strata=np.concatenate([analysis.design.outside_strata, strata[~keep]]),
        ),
    )
    assert estimate(thinned).metric == "linear_coefficient"
    with pytest.raises(NotComputedError) as error:
        estimate(
            Analysis(
                row=thinned.row,
                frame=thinned.frame,
                levels=thinned.levels,
                seed=1,
                design=Design(thinned.design.weight, thinned.design.cluster, thinned.design.strata),
            )
        )
    assert error.value.reason == "design_invalid"


def test_the_design_widens_the_interval_that_clusters_and_strata_imply():
    plain = estimate(_analysis("linear_regression", "weight"))
    clustered = estimate(_analysis("linear_regression", "weight_cluster_strata"))
    assert clustered.ci_high - clustered.ci_low > plain.ci_high - plain.ci_low


@pytest.mark.parametrize("family", ["pearson", "chi_square", "anova"])
def test_a_family_without_a_design_based_estimator_is_not_computed_under_a_design(family):
    analysis = _analysis("mean_difference", "weight")
    analysis = Analysis(
        row=analysis.row.model_copy(update={"family": family}),
        frame=analysis.frame,
        levels=analysis.levels,
        seed=1,
        design=analysis.design,
    )
    with pytest.raises(NotComputedError) as error:
        estimate(analysis)
    assert error.value.reason == "design_unsupported"


def test_a_fallback_family_outside_the_survey_list_is_not_computed_under_a_design():
    with pytest.raises(NotComputedError) as error:
        estimate(_analysis("mean_difference", "weight"), "rank_difference")
    assert error.value.reason == "design_unsupported"


def test_a_stratum_with_one_cluster_is_design_invalid_and_never_a_zero_variance():
    analysis = _analysis("linear_regression", "weight_cluster_strata")
    strata = np.asarray(analysis.design.strata).copy()
    cluster = np.asarray(analysis.design.cluster).copy()
    strata[0], cluster[0] = "lonely", "only"
    lonely = Analysis(
        row=analysis.row,
        frame=analysis.frame,
        levels=analysis.levels,
        seed=1,
        design=Design(analysis.design.weight, cluster, strata),
    )
    with pytest.raises(NotComputedError) as error:
        estimate(lonely)
    assert error.value.reason == "design_invalid"


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_a_weight_that_is_not_positive_is_design_invalid(bad):
    analysis = _analysis("linear_regression", "weight_cluster")
    weight = np.asarray(analysis.design.weight).copy()
    weight[3] = bad
    broken = Analysis(
        row=analysis.row,
        frame=analysis.frame,
        levels=analysis.levels,
        seed=1,
        design=Design(weight, analysis.design.cluster, analysis.design.strata),
    )
    with pytest.raises(NotComputedError) as error:
        estimate(broken)
    assert error.value.reason == "design_invalid"


def test_a_design_with_fewer_clusters_than_the_model_needs_is_design_invalid():
    analysis = _analysis("linear_regression", "weight_cluster")
    cluster = np.where(np.arange(len(DATA)) % 2 == 0, "a", "b")
    broken = Analysis(
        row=analysis.row,
        frame=analysis.frame,
        levels=analysis.levels,
        seed=1,
        design=Design(analysis.design.weight, cluster, np.full(len(DATA), "")),
    )
    with pytest.raises(NotComputedError) as error:
        estimate(broken)
    assert error.value.reason == "design_invalid"


# An oversampled subgroup (10% of the population, half of the sample) is more often exposed and
# has more events, so the plain difference of proportions is biased and the weighted one is not.
SHARE, EXPOSED, EVENT = 0.1, (0.8, 0.2), (0.8, 0.1)


def _population_difference() -> float:
    shares = (SHARE, 1 - SHARE)
    exposed = [s * e for s, e in zip(shares, EXPOSED, strict=True)]
    unexposed = [s * (1 - e) for s, e in zip(shares, EXPOSED, strict=True)]
    with_event = sum(m * p for m, p in zip(exposed, EVENT, strict=True)) / sum(exposed)
    without = sum(m * p for m, p in zip(unexposed, EVENT, strict=True)) / sum(unexposed)
    return with_event - without


def _oversampled() -> Analysis:
    rng = np.random.default_rng(7)
    n = 6000
    subgroup = np.arange(n) < n // 2
    exposed = rng.random(n) < np.where(subgroup, EXPOSED[0], EXPOSED[1])
    event = rng.random(n) < np.where(subgroup, EVENT[0], EVENT[1])
    frame = pd.DataFrame(
        {
            "event": np.where(event, "yes", "no").astype(object),
            "group": np.where(exposed, "trt", "ctl").astype(object),
        }
    )
    weight = np.where(subgroup, SHARE / 0.5, (1 - SHARE) / 0.5)
    row = _row(
        {
            "family": "two_proportion", "exposure": "group", "outcome": "event",
            "covariates": [], "reference_level": "ctl", "event_level": "yes",
        }
    )  # fmt: skip
    design = Design(weight, np.arange(n).astype(str), np.full(n, ""))
    return Analysis(row=row, frame=frame, levels={}, seed=1, design=design)


def test_a_weighted_estimate_of_an_oversampled_population_covers_the_population_value():
    truth = _population_difference()
    assert truth == pytest.approx(0.19, abs=0.01)
    analysis = _oversampled()
    weighted = estimate(analysis)
    plain = estimate(
        Analysis(
            row=analysis.row, frame=analysis.frame, levels=analysis.levels, seed=1, design=None
        )
    )
    assert weighted.ci_low <= truth <= weighted.ci_high
    assert not plain.ci_low <= truth <= plain.ci_high
