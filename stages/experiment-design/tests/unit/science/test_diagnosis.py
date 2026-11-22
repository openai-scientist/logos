"""Design diagnosis by simulation on a twin: planted effect, power, false positives, golden."""

import math
from functools import cache

import numpy as np
import pandas as pd
import pytest
from logos_analysis.registry import Analysis
from logos_analysis.twin import draw_twin, twin_card
from logos_contract.artifacts import IndexedExperiment
from logos_tables.relations import relations
from scipy import stats

from logos_experiment_design.science import diagnosis
from logos_experiment_design.science.diagnosis import (
    DiagnosisSettings,
    RepeatedUnits,
    diagnose,
    plant,
)

N = 2_000
SESOI = 1.5
SETTINGS = DiagnosisSettings(power_reps=200)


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
        "outcome": ["hours"],
        "exposure": ["group"],
        "reference_level": "control",
        "covariates": [],
    }
    return IndexedExperiment(**{**base, **changes})


@cache
def release() -> dict:
    rng = np.random.default_rng(3)
    n = 20_000
    age = np.clip(np.round(rng.normal(38, 11, n)), 18, 70)
    treated = rng.random(n) < 1 / (1 + np.exp(-(age - 38) / 10))
    table = pd.DataFrame(
        {
            "age": age,
            "group": np.where(treated, "treated", "control"),
            "hours": rng.gamma(9, 4.5, n),
        }
    ).astype(str)
    return relations(
        table,
        {
            "columns": [
                {"name": "age", "kind": "numeric"},
                {"name": "group", "kind": "categorical", "levels": ["control", "treated"]},
                {"name": "hours", "kind": "numeric"},
            ],
            "related": ["age", "group"],
            "min_cell": 5,
            "max_levels": 3,
        },
    )


@cache
def card():
    return twin_card(release(), [{"column": "age", "measure": "scale"}], 5)


def draw(n: int, seed: int) -> pd.DataFrame:
    return draw_twin(release(), card(), n, seed)


@cache
def result() -> dict:
    return diagnose(program(), card(), draw, N, SESOI, "> 0", SETTINGS)


def reference_power() -> float:
    """Pooled two-sample t power at the SESOI from the release (its sd and its group shares)."""
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    n1, n2 = N * share, N * (1 - share)
    ncp = SESOI / (answer["columns"]["hours"]["sd"] * math.sqrt(1 / n1 + 1 / n2))
    df = N - 2
    critical = stats.t.ppf(0.975, df)
    return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))


def test_population_effect_of_the_planted_strength_equals_the_sesoi():
    planted = result()["planted"]
    assert planted["gamma"] > 0
    assert planted["theta"] == pytest.approx(SESOI, rel=0.02)


def test_intervals_cover_the_planted_effect_at_their_level():
    planted = result()["planted"]
    assert planted["reps"] == SETTINGS.power_reps
    mcse = math.sqrt(0.95 * 0.05 / planted["reps"])
    assert abs(planted["coverage"] - 0.95) <= 3 * mcse


def test_estimates_are_unbiased_for_the_planted_effect():
    planted = result()["planted"]
    assert abs(planted["bias"]) <= 3 * planted["mcse_bias"]
    assert planted["mean_estimate"] == pytest.approx(planted["theta"] + planted["bias"])


def test_power_matches_the_noncentral_t_reference():
    power = result()["power"]
    assert power["reps"] == SETTINGS.power_reps
    assert power["n"] == N
    assert 0.3 < power["value"] < 0.95
    assert abs(power["value"] - reference_power()) <= 3 * power["mcse"]
    assert power["mcse"] == pytest.approx(
        math.sqrt(power["value"] * (1 - power["value"]) / power["reps"])
    )


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_sensitivity_power_matches_the_noncentral_t_reference(factor):
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    n1, n2 = N * share, N * (1 - share)
    sd = answer["columns"]["hours"]["sd"]
    ncp = factor * SESOI / (sd * math.sqrt(1 / n1 + 1 / n2))
    critical = stats.t.ppf(0.975, N - 2)
    expected = stats.nct.sf(critical, N - 2, ncp) + stats.nct.cdf(-critical, N - 2, ncp)
    (point,) = [p for p in result()["sesoi_sensitivity"]["points"] if p["factor"] == factor]
    assert point["power"] == pytest.approx(float(expected), abs=0.02)
    assert point["standardized_sesoi"] == pytest.approx(factor * SESOI / sd, rel=0.05)


def test_the_rows_the_sesoi_needs_are_the_smallest_equal_groups_the_noncentral_t_reaches():
    entry = result()
    d = SESOI / entry["sesoi_sensitivity"]["sd"]

    def power(per_arm: int) -> float:
        ncp, df = d * math.sqrt(per_arm / 2), 2 * per_arm - 2
        critical = stats.t.ppf(0.975, df)
        return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))

    per_arm = next(n for n in range(2, 10_000) if power(n) >= 0.8)
    equal = {**entry, "sesoi_sensitivity": {**entry["sesoi_sensitivity"], "sizes": [500, 500]}}
    assert diagnosis.required_n_at_sesoi(equal, 0.8) == 2 * per_arm
    assert diagnosis.required_n_at_sesoi({**entry, "sesoi_sensitivity": None}, 0.8) is None


def test_the_rows_the_sesoi_needs_follow_the_observed_group_sizes():
    entry = result()
    sd = entry["sesoi_sensitivity"]["sd"]
    unequal = {**entry, "sesoi_sensitivity": {**entry["sesoi_sensitivity"], "sizes": [610, 39]}}
    share = 610 / (610 + 39)

    def power(total: int) -> float:
        n1 = min(max(2, round(total * share)), total - 2)
        n2 = total - n1
        ncp, df = abs(entry["sesoi"]) / (sd * math.sqrt(1 / n1 + 1 / n2)), total - 2
        critical = stats.t.ppf(1 - entry["alpha"] / 2, df)
        return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))

    expected = next(n for n in range(4, 100_000) if power(n) >= 0.8)
    assert diagnosis.required_n_at_sesoi(unequal, 0.8) == expected
    assert expected > diagnosis.required_n_at_sesoi(
        {**unequal, "sesoi_sensitivity": {**unequal["sesoi_sensitivity"], "sizes": [1, 1]}}, 0.8
    )


def test_the_false_positive_rate_is_the_significant_share_of_the_null_replicates():
    entry = result()
    null = entry["null"]
    assert null["measured_on"] == diagnosis.NULL_REPLICATES
    # every replicate twin computed with no effect, the same twins the power was measured on
    assert null["replicates"] == entry["power"]["reps"] == SETTINGS.power_reps
    assert 0.02 <= null["false_positive_rate"] <= 0.08
    rate = null["false_positive_rate"]
    assert null["mcse"] == pytest.approx(math.sqrt(rate * (1 - rate) / null["replicates"]))


def test_the_null_replicates_see_an_effect_when_the_twin_holds_one():
    # positive control: the same count on twins whose outcome follows the exposure is not a
    # false-positive rate but a power, so the count can move away from the level
    def related(n: int, seed: int) -> pd.DataFrame:
        frame = draw(n, seed)
        shift = np.where(frame["group"] == "treated", 4 * SESOI, 0.0)
        frame["hours"] = pd.to_numeric(frame["hours"]) + shift
        return frame

    small = DiagnosisSettings(power_reps=30)
    entry = diagnose(program(), card(), related, N, SESOI, "> 0", small)
    assert entry["null"]["false_positive_rate"] > 0.5
    assert result()["null"]["false_positive_rate"] < 0.1


# -- planting -----------------------------------------------------------------------------------


def test_plant_with_a_given_strength_has_that_latent_correlation():
    rng = np.random.default_rng(2)
    n = 40_000
    frame = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n)})
    analysis = Analysis(
        row=program(outcome=["y"], exposure=["x"], reference_level=None, covariates=[]),
        frame=frame,
        levels={},
        seed=0,
    )
    gamma = 1.0
    planted = plant(analysis, gamma, 4)
    expected = gamma / math.sqrt(1 + gamma**2)  # the Pearson correlation of the latent scores
    assert planted.frame["y"].corr(planted.frame["x"]) == pytest.approx(expected, abs=0.02)


# -- direction, level, interval ------------------------------------------------------------------


def test_equivalence_power_counts_null_intervals_inside_the_band():
    entry = diagnose(program(), card(), draw, N, SESOI, "≈ 0", SETTINGS)
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    se = answer["columns"]["hours"]["sd"] * math.sqrt(1 / (N * share) + 1 / (N * (1 - share)))
    # a null estimate is normal around 0; its interval is inside the band when
    # |estimate| < SESOI - 1.96 se
    expected = 2 * stats.norm.cdf((SESOI - 1.959964 * se) / se) - 1
    assert abs(entry["power"]["value"] - expected) <= 3 * entry["power"]["mcse"] + 0.01
    # with the effect at the SESOI the upper end of the interval is above it 97.5 % of the time
    assert entry["null"]["false_positive_rate"] <= 0.08
    # measured on the replicates at the SESOI, not on the null ones
    assert entry["null"]["measured_on"] == diagnosis.AT_SESOI
    assert entry["null"]["replicates"] == entry["planted"]["reps"]
    assert entry["closed_form"] is None
    assert entry["planted"]["theta"] == pytest.approx(SESOI, rel=0.02)
    assert any("equivalence" in note for note in entry["notes"])


# -- rows that repeat a unit ---------------------------------------------------------------------

UNITS = RepeatedUnits(n_units=300, icc_exposure=1.0, icc_outcome=0.6)
UNIT_ROWS = 2_400  # 300 units of 8 rows
UNIT_SESOI = 2.7
FEW = DiagnosisSettings(power_reps=200)


def reference_power_at(rows: float, sesoi: float) -> float:
    """Pooled two-sample t power for ``rows`` independent rows with the release's sd and shares."""
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    ncp = sesoi / (
        answer["columns"]["hours"]["sd"] * math.sqrt(1 / (rows * share) + 1 / (rows * (1 - share)))
    )
    df = rows - 2
    critical = stats.t.ppf(0.975, df)
    return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))


def test_an_outcome_icc_of_0_6_over_300_units_of_8_rows_gives_the_power_of_462_independent_rows():
    """The cluster-level calculation: 300 unit means of variance sd^2 (icc + (1 - icc) / 8) have
    the information of 300 / 0.65 = 461.5 independent rows. The same rows taken as independent
    give a power near 1."""
    clustered = diagnose(program(), card(), draw, UNIT_ROWS, UNIT_SESOI, "> 0", FEW, UNITS)
    independent = diagnose(program(), card(), draw, UNIT_ROWS, UNIT_SESOI, "> 0", FEW)
    expected = reference_power_at(300 / 0.65, UNIT_SESOI)
    assert expected == pytest.approx(0.574, abs=0.03)
    power = clustered["power"]
    assert abs(power["value"] - expected) <= 3 * power["mcse"] + 0.02
    assert clustered["closed_form"]["power"] == pytest.approx(expected, abs=0.03)
    assert independent["power"]["value"] > 0.95
    assert clustered["repeated_units"] == {
        "n_rows": UNIT_ROWS,
        "n_units": 300,
        "icc_exposure": 1.0,
        "icc_outcome": 0.6,
        "design_effect": pytest.approx(5.2),
        "n_effective": 462,
    }
    assert any("5.20" in note for note in clustered["notes"])
    assert "repeated_units" not in independent
