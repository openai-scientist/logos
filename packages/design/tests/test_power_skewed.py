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


def _found(n_a: int, n_b: int, shift: float, studies: int = 4000, sigma: float = 1.5) -> float:
    """How often the harness's interval (the wider of Welch's and Student's) leaves out 0, on
    fresh rows of the true outcome."""
    rng = np.random.default_rng(1)
    a = np.exp(rng.normal(0, sigma, (studies, n_a))) + shift
    b = np.exp(rng.normal(0, sigma, (studies, n_b)))
    var_a, var_b = a.var(axis=1, ddof=1), b.var(axis=1, ddof=1)
    va, vb = var_a / n_a, var_b / n_b
    df = (va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    half = np.maximum(
        stats.t.ppf(0.975, df) * np.sqrt(va + vb),
        stats.t.ppf(0.975, n_a + n_b - 2) * np.sqrt(pooled * (1 / n_a + 1 / n_b)),
    )
    return float((np.abs(a.mean(axis=1) - b.mean(axis=1)) > half).mean())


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
    interval of width 0 looked found (power 0.86). Power is not estimated instead."""
    for values in ([0.0] * 390 + [1.0] * 10, [2.0] * 400):
        d = _direct(values, 3, 3, 0.5)
        assert d.power_at_sesoi is None
        assert "not estimated" in d.note
