"""The regression families on rows that repeat a unit (``cluster_reference.R``).

The reference is ``sandwich::vcovCL(fit, cluster, type = "HC1")`` (the CR1 factor) with
``lmtest::coeftest``: ``df = G - 1`` for the linear model, the normal reference for the logistic.
The linear values match to 1e-8. The logistic standard error comes from a Newton fit against the
IRLS fit of ``glm``, so the logistic values match to 1e-5."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from scipy import stats

from logos_analysis.frame import repeated_unit_codes
from logos_analysis.program import estimate_program, prepare
from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate
from logos_analysis.registry.regression import FEW_CLUSTERS, exposure_t, se_method
from tests.helpers import SEED, experiment, make_card, survey

FIXTURES = Path(__file__).parent.parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "cluster_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "cluster_reference.csv", dtype=str, keep_default_na=False)
TOLERANCE = {"linear_regression": 1e-8, "logistic_regression": 1e-5}
SCENARIOS = list(REFERENCE["expected"])


def _analysis(name: str, *, units: bool = True) -> Analysis:
    spec = REFERENCE["specs"][name]
    block = DATA[DATA.scenario == name].reset_index(drop=True)
    variables = [spec["outcome"], spec["exposure"], *spec["covariates"]]
    frame = pd.DataFrame(
        {c: block[c].astype(float) if c in spec["numeric"] else block[c] for c in variables}
    )
    row = IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family=spec["family"],
        exposure=[spec["exposure"]],
        outcome=[spec["outcome"]],
        covariates=spec["covariates"],
        event_level=spec.get("event_level"),
    )
    codes = repeated_unit_codes(block["unit"])
    return Analysis(
        row=row, frame=frame, levels={}, seed=1, units=codes if units else None, unit_column="unit"
    )


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "cluster_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest


@pytest.mark.parametrize("name", SCENARIOS)
def test_clustered_estimate_interval_and_p_match_r(name):
    expected = REFERENCE["expected"][name]
    tolerance = TOLERANCE[REFERENCE["specs"][name]["family"]]
    result = estimate(_analysis(name))
    assert result.value == pytest.approx(expected["estimate"], abs=tolerance)
    assert result.ci_low == pytest.approx(expected["ci_low"], abs=tolerance)
    assert result.ci_high == pytest.approx(expected["ci_high"], abs=tolerance)
    assert result.ci90_low == pytest.approx(expected["ci90_low"], abs=tolerance)
    assert result.ci90_high == pytest.approx(expected["ci90_high"], abs=tolerance)
    assert result.p_value == pytest.approx(expected["p"], abs=tolerance)
    assert result.n_used == expected["n"]
    assert (result.ci_high - result.ci_low) / 2 > 0
    if REFERENCE["specs"][name]["family"] == "linear_regression":
        assert result.residual_df == expected["residual_df"]
    else:
        assert result.residual_df is None


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_unit_count_is_a_diagnostic_and_bad_below_the_floor(name):
    expected = REFERENCE["expected"][name]
    (check,) = [c for c in diagnose(_analysis(name)) if c.check == "few_clusters"]
    assert check.value == expected["clusters"]
    assert check.bad == (expected["clusters"] < FEW_CLUSTERS)


@pytest.mark.parametrize("name", SCENARIOS)
def test_independent_rows_have_no_cluster_diagnostic_and_a_named_method(name):
    alone = _analysis(name, units=False)
    assert all(c.check != "few_clusters" for c in diagnose(alone))
    clustered = se_method(_analysis(name))
    assert clustered == "cluster_cr1"
    family = REFERENCE["specs"][name]["family"]
    assert se_method(alone) == ("hc3" if family == "linear_regression" else "model")


@pytest.mark.parametrize("name", ["linear_clustered", "logistic_clustered"])
def test_clustering_widens_the_interval_of_rows_that_repeat_a_unit(name):
    """Positive control: a unit's rows move together, so the independent-rows interval is too
    narrow and the clustered one is wider."""
    clustered, alone = estimate(_analysis(name)), estimate(_analysis(name, units=False))
    assert clustered.value == pytest.approx(alone.value)
    assert (clustered.ci_high - clustered.ci_low) > 1.1 * (alone.ci_high - alone.ci_low)


def test_a_row_copied_three_times_has_the_interval_of_the_row_only_when_clustered():
    base = _analysis("linear_clustered", units=False)
    frame = pd.concat([base.frame] * 3, ignore_index=True)
    units = np.tile(np.arange(len(base.frame)), 3)
    once = estimate(base)
    independent = estimate(Analysis(row=base.row, frame=frame, levels={}, seed=1))
    clustered = estimate(Analysis(row=base.row, frame=frame, levels={}, seed=1, units=units))
    width = lambda e: e.ci_high - e.ci_low  # noqa: E731
    assert width(independent) < 0.65 * width(once)
    assert width(clustered) == pytest.approx(width(once), rel=0.1)
    assert width(clustered) > 1.4 * width(independent)


def test_rows_with_no_repeated_unit_equal_the_independent_rows_result():
    frame = survey().assign(uid=lambda f: [f"s{i}" for i in range(len(f))])
    card = make_card("a" * 64)
    program = experiment(
        rows="all", family="linear_regression", exposure=["age"], covariates=["group"]
    )
    named = prepare(program, card, frame, SEED, unit_column="uid")
    plain = prepare(program, card, frame, SEED)
    assert named.units is None and named.unit_column is None
    assert estimate_program(named) == estimate_program(plain)
    assert se_method(named) == "hc3"


def test_prepare_numbers_the_units_among_the_rows_used_only():
    frame = survey().assign(uid=lambda f: [f"s{i // 2}" for i in range(len(f))])
    card = make_card("a" * 64)
    program = experiment(
        rows="all", family="linear_regression", exposure=["age"], covariates=["group"]
    )
    named = prepare(program, card, frame, SEED, unit_column="uid")
    assert named.unit_column == "uid"
    assert len(named.units) == len(named.frame)
    # a part that keeps one row of every pair has no repeated unit
    one_each = np.arange(len(frame)) % 2 == 0
    assert prepare(program, card, frame, SEED, one_each, unit_column="uid").units is None
    assert se_method(named) == "cluster_cr1"
    wide = estimate_program(named)
    narrow = estimate_program(prepare(program, card, frame, SEED))
    assert wide.p_value != narrow.p_value


def test_a_column_the_table_lacks_leaves_the_rows_independent():
    frame = survey()
    program = experiment(rows="all", family="linear_regression", exposure=["age"])
    assert prepare(program, make_card("a" * 64), frame, SEED, unit_column="absent").units is None


def test_all_rows_in_one_unit_cannot_be_clustered():
    base = _analysis("linear_clustered", units=False)
    one = Analysis(
        row=base.row, frame=base.frame, levels={}, seed=1, units=np.zeros(len(base.frame), int)
    )
    with pytest.raises(NotComputedError) as failure:
        estimate(one)
    assert failure.value.reason == "too_few_rows"


def test_families_without_clustering_report_their_own_method():
    base = _analysis("linear_clustered")
    assert se_method(base, AnalysisFamily.ordinal_regression) == "model"
    assert se_method(base, AnalysisFamily.rank_difference) == "model"


# -- mean_difference on rows that repeat a unit --------------------------------------------------


def _repeated_table(seed: int, units: int = 60, size: int = 5, icc: float = 0.3) -> pd.DataFrame:
    """No effect: the exposure is fixed per unit and the outcome shares ``icc`` within a unit."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), size)
    shared = np.repeat(rng.normal(size=units), size)
    outcome = np.sqrt(icc) * shared + np.sqrt(1 - icc) * rng.normal(size=units * size)
    group = np.repeat(rng.integers(0, 2, units), size)
    return pd.DataFrame({"unit": unit, "g": np.where(group == 1, "b", "a"), "y": outcome})


def _difference(table: pd.DataFrame, *, repeated: bool = True) -> Analysis:
    row = IndexedExperiment(
        experiment_id="A1", type="analysis", hypothesis_ids=["H1"], datasets=["D1"],
        baselines=[], metrics=[], controls=[], plan_section="## A1",
        family=AnalysisFamily.mean_difference, exposure=["g"], outcome=["y"],
        reference_level="a",
    )  # fmt: skip
    units = repeated_unit_codes(table["unit"]) if repeated else None
    return Analysis(
        row=row,
        frame=table[["g", "y"]],
        levels={"g": ["a", "b"]},
        seed=1,
        units=units,
        unit_column="unit" if repeated else None,
    )


def _cr1_by_hand(table: pd.DataFrame) -> tuple[float, float, float, int]:
    """The coefficient of the group indicator, its CR1 standard error and its t-based p, from the
    sandwich formula written out: (X'X)^-1 (sum_g X_g' e_g e_g' X_g) (X'X)^-1 times
    G / (G - 1) * (n - 1) / (n - k)."""
    x = np.column_stack([np.ones(len(table)), (table["g"] == "b").to_numpy(float)])
    y = table["y"].to_numpy()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((2, 2))
    for _, rows in table.groupby("unit").indices.items():
        score = x[rows].T @ residual[rows]
        meat += np.outer(score, score)
    n, k, groups = len(y), 2, table["unit"].nunique()
    factor = groups / (groups - 1) * (n - 1) / (n - k)
    se = float(np.sqrt(factor * (bread @ meat @ bread)[1, 1]))
    p = float(2 * stats.t.sf(abs(beta[1] / se), groups - 1))
    return float(beta[1]), se, p, groups


def test_the_clustered_mean_difference_equals_the_cr1_sandwich_written_out():
    table = _repeated_table(3)
    value, se, p, groups = _cr1_by_hand(table)
    result = estimate(_difference(table))
    half = stats.t.ppf(0.975, groups - 1) * se
    assert result.metric == "mean_difference"
    assert result.value == pytest.approx(value, abs=1e-10)
    assert result.se == pytest.approx(se, abs=1e-10)
    assert result.p_value == pytest.approx(p, abs=1e-10)
    assert result.ci_low == pytest.approx(value - half, abs=1e-10)
    assert result.ci_high == pytest.approx(value + half, abs=1e-10)
    assert result.df == groups - 1
    assert result.n_used == len(table)
    assert result.min_cell == table["g"].value_counts().min()
    # the value is still the difference of the group means, other minus reference
    means = table.groupby("g")["y"].mean()
    assert result.value == pytest.approx(means["b"] - means["a"], abs=1e-10)


def test_the_clustered_mean_difference_names_its_method_and_counts_its_units():
    table = _repeated_table(3)
    assert se_method(_difference(table), AnalysisFamily.mean_difference) == "cluster_cr1"
    assert se_method(_difference(table, repeated=False), AnalysisFamily.mean_difference) == "model"
    (check,) = [c for c in diagnose(_difference(table)) if c.check == "few_clusters"]
    assert (check.value, check.bad) == (60.0, False)
    assert diagnose(_difference(table, repeated=False)) == []


def test_a_null_table_with_repeated_units_is_not_significant_more_often_than_alpha():
    """No effect, 60 units of 5 rows, ICC 0.3. Treating the rows as independent gives a false
    positive rate near 0.23; the clustered difference stays within alpha plus Monte Carlo error
    (the standard error of a rate of 0.05 over 250 tables is 0.014)."""
    tables = [_repeated_table(seed) for seed in range(250)]
    clustered = np.mean([estimate(_difference(t)).p_value < 0.05 for t in tables])
    independent = np.mean([estimate(_difference(t, repeated=False)).p_value < 0.05 for t in tables])
    assert clustered <= 0.05 + 3 * 0.014
    assert independent >= 0.15


def test_the_exposure_t_alone_is_the_clustered_t_of_r():
    expected = REFERENCE["expected"]["linear_clustered"]
    assert exposure_t(_analysis("linear_clustered")) == pytest.approx(
        expected["estimate"] / expected["se"], rel=1e-7
    )
    # control: without the units the t is another number, so the units entered the statistic
    alone = exposure_t(_analysis("linear_clustered", units=False))
    assert alone != pytest.approx(expected["estimate"] / expected["se"], rel=0.05)


def test_all_rows_in_one_unit_cannot_give_a_clustered_mean_difference():
    table = _repeated_table(3).assign(unit=0)
    with pytest.raises(NotComputedError) as failure:
        estimate(_difference(table))
    assert failure.value.reason == "too_few_rows"
