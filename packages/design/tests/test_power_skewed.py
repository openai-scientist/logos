"""The power Design promises for a difference of two means on a skewed outcome with a small
group: drawn from the outcome's own shape on the exploration rows, read by the interval the
analysis uses. The normal approximation promised 0.083 at the margin where the sealed test found
0.018 (the bench's calibration: a lognormal outcome, log spread 1.5, 20 rows against 180)."""

from __future__ import annotations

import pytest
from fixtures import gpa_data, gpa_decisions, gpa_question

from logos_design import fill
from logos_design.fill import Aggregates

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")


def _found(n_a: int, n_b: int, shift: float, studies: int = 4000) -> float:
    """How often the harness's interval (the wider of Welch's and Student's) leaves out 0, on
    fresh rows of the true outcome."""
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(studies):
        a = np.exp(rng.normal(0, 1.5, n_a)) + shift
        b = np.exp(rng.normal(0, 1.5, n_b))
        va, vb = a.var(ddof=1) / n_a, b.var(ddof=1) / n_b
        df = (va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
        pooled = ((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2)
        half = max(
            stats.t.ppf(0.975, df) * np.sqrt(va + vb),
            stats.t.ppf(0.975, n_a + n_b - 2) * np.sqrt(pooled * (1 / n_a + 1 / n_b)),
        )
        hits += abs(a.mean() - b.mean()) > half
    return hits / studies


def _promised(explored: np.ndarray, n_a: int, n_b: int, margin: float):
    k = 400
    quantiles = [float(v) for v in np.quantile(explored, (np.arange(k) + 0.5) / k)]
    agg = Aggregates(n_a=n_a, n_b=n_b, sd=float(explored.std(ddof=1)), outcome_quantiles=quantiles)
    d = gpa_decisions(sesoi=margin, variables=[])
    return fill(gpa_question(), gpa_data(), d, aggregates=agg).protocol.diagnosis


def test_a_skewed_outcome_in_a_small_group_does_not_promise_too_much_power():
    explored = np.exp(np.random.default_rng(2).normal(0, 1.5, 2000))  # pooled, no group read
    diagnosis = _promised(explored, 20, 180, 1.0)
    assert diagnosis is not None and diagnosis.method == "simulated"
    found = _found(20, 180, 1.0)
    assert diagnosis.power_at_sesoi == pytest.approx(found, abs=0.02)
    assert diagnosis.inputs["seed"] and "Simulated" in diagnosis.note


def test_the_simulated_power_is_the_same_for_the_same_plan():
    explored = np.exp(np.random.default_rng(3).normal(0, 1.0, 500))
    first, again = (_promised(explored, 50, 150, 0.5) for _ in range(2))
    assert first.curve == again.curve


def test_a_normal_outcome_promises_what_the_normal_approximation_does():
    explored = np.random.default_rng(4).normal(0, 1, 2000)
    diagnosis = _promised(explored, 100, 100, 0.4)
    # sd 1, 100 rows each: se 0.141, power at 0.4 is about 0.80
    assert diagnosis.power_at_sesoi == pytest.approx(0.80, abs=0.03)


def _direct(quantiles, n_a, n_b, sesoi, **kw):
    from logos_design import diagnosis

    common = dict(alpha=0.05, target=0.8, margins=[0.5, 1.0], comparisons=1,
                  multiplicity="none_needed", inputs={}, seed=1000)  # fmt: skip
    return diagnosis.simulated(quantiles, n_a, n_b, sesoi=sesoi, **{**common, **kw})


def test_an_outcome_with_almost_no_spread_is_not_promised_power():
    """390 zeros and 10 ones, 3 rows a group: most studies have no spread, and any shift of an
    interval of width 0 looked found (power 0.86, adequate). Power is not estimated instead."""
    for values in ([0.0] * 390 + [1.0] * 10, [2.0] * 400):
        d = _direct(values, 3, 3, 0.5)
        assert d.power_at_sesoi is None and d.adequate is None
        assert "not estimated" in d.note


def test_large_groups_are_simulated_too_and_once_per_counts():
    from logos_design import diagnosis

    explored = np.exp(np.random.default_rng(2).normal(0, 1.5, 2000))
    d = _promised(explored, 20, 20001, 1.0)
    assert d.method == "simulated"
    hits = diagnosis._studies.cache_info().hits
    _promised(explored, 20, 20001, 1.0)
    assert diagnosis._studies.cache_info().hits == hits + 1
    # 20 rows against many: the small group still decides, as in the 20 against 180 case
    assert d.power_at_sesoi == pytest.approx(_found(20, 2000, 1.0, studies=1500), abs=0.03)


def test_the_interval_is_chosen_at_the_standard_s_level_and_tested_at_the_family_s():
    from logos_design import diagnosis

    values = [float(v) for v in np.exp(np.random.default_rng(5).normal(0, 1, 400))]
    d = _direct(values, 30, 120, 0.8, comparisons=3, multiplicity="holm", base=0.05)
    e, se, df = diagnosis._studies(tuple(values), 30, 120, 1000, 2000, 0.05)
    half = stats.t.ppf(1 - 0.05 / 6, df) * se
    expected = np.mean((e + 0.8 - half > 0) | (e + 0.8 + half < 0))
    assert d.alpha == pytest.approx(0.05 / 3, abs=1e-6)
    assert d.power_at_sesoi == pytest.approx(round(float(expected), 4))


def test_the_plan_keeps_a_hash_and_a_summary_of_the_quantiles_not_all_of_them():
    explored = np.exp(np.random.default_rng(2).normal(0, 1.5, 2000))
    d = _promised(explored, 20, 180, 1.0)
    assert d.inputs["outcome_quantiles"] == 400
    assert len(d.inputs["outcome_quantiles_sha256"]) == 64
    assert set(d.inputs["outcome_summary"]) >= {"q0", "q50", "q100"}


def test_the_spread_of_a_skewed_outcome_read_on_few_rows_does_not_promise_too_much():
    """A lognormal outcome (log spread 1), 60 rows against 60, its shape read on 480
    exploration rows: read as it is, the spread is low more often than high (the rare large
    values are missed) and the promise was 0.803 where the test found 0.751 (the bench's
    calibration). Planned at its 80% upper limit (Browne 1995), the promise is not above what the
    test finds in most exploration samples: 70% of 30 here, where read as it is 43% were."""
    found = _found_sigma(60, 60, 1.0, 1.0)
    promised = []
    for seed in range(30):
        explored = np.exp(np.random.default_rng(100 + seed).normal(0, 1.0, 480))
        k = 400
        quantiles = [float(v) for v in np.quantile(explored, (np.arange(k) + 0.5) / k)]
        sd = float(explored.std(ddof=1))
        agg = Aggregates(n_a=60, n_b=60, sd=sd, outcome_quantiles=quantiles, share_rows=480)
        d = fill(gpa_question(), gpa_data(), gpa_decisions(sesoi=1.0, variables=[]),
                 aggregates=agg).protocol.diagnosis  # fmt: skip
        assert d.inputs["planned_sd"] > d.inputs["read_sd"]
        promised.append(d.power_at_sesoi)
    assert np.mean(np.array(promised) <= found + 0.005) >= 0.65


def _found_sigma(n_a: int, n_b: int, shift: float, sigma: float, studies: int = 4000) -> float:
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(studies):
        a = np.exp(rng.normal(0, sigma, n_a)) + shift
        b = np.exp(rng.normal(0, sigma, n_b))
        va, vb = a.var(ddof=1) / n_a, b.var(ddof=1) / n_b
        df = (va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
        pooled = ((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2)
        welch = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
        student = stats.t.ppf(0.975, n_a + n_b - 2) * np.sqrt(pooled * (1 / n_a + 1 / n_b))
        hits += abs(a.mean() - b.mean()) > max(welch, student)
    return hits / studies
