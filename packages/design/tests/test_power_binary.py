"""The power Design promises for a difference of two shares: never above what the study has.

A share counted on few rows can be low by chance, and a share further from 0.5 promises a
narrower interval: on 300 rows of the bank table (11.3% positive) a share read as 9% promised
0.093 at the margin, and the study found 0.071 in 2000 runs (the bench's calibration)."""

from __future__ import annotations

import pytest
from fixtures import gpa_data, gpa_decisions, gpa_question

from logos_design import fill, precision
from logos_design.fill import Aggregates
from logos_design.model import Sealed

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")


def _welch_power(p_a: float, p_b: float, n_a: int, n_b: int) -> float:
    """The exact chance the harness's Welch interval on the 0/1 outcome leaves out 0."""
    xa, xb = np.arange(n_a + 1), np.arange(n_b + 1)
    weight = np.outer(stats.binom.pmf(xa, n_a, p_a), stats.binom.pmf(xb, n_b, p_b))
    a, b = (xa / n_a)[:, None], (xb / n_b)[None, :]
    va, vb = a * (1 - a) / (n_a - 1), b * (1 - b) / (n_b - 1)
    se = np.sqrt(va + vb)
    with np.errstate(all="ignore"):
        df = (va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
        q = stats.t.ppf(0.975, np.where(np.isfinite(df) & (df > 0), df, 1))
    return float((weight * ((np.abs(a - b) > q * se) & (se > 0))).sum())


def _promised(share: float, n: int, margin: float) -> float:
    data = gpa_data(outcome_kind="binary", positive_class="yes")
    d = gpa_decisions(primary_metric="risk_difference", sesoi=margin, variables=[])
    agg = Aggregates(n_a=n // 2, n_b=n // 2, p_a=share, p_b=share, share_rows=n)
    diagnosis = fill(gpa_question(), data, d, aggregates=agg).protocol.diagnosis
    assert diagnosis is not None
    return next(c.power for c in diagnosis.curve if c.margin == pytest.approx(margin))


@pytest.mark.parametrize("times", [1, 2])
def test_a_share_read_low_on_few_rows_does_not_promise_too_much_power(times):
    margin = 0.02 * times
    found = _welch_power(0.1126 + margin, 0.1126, 150, 150)
    # the normal approximation Design uses is itself off by a few thousandths at this size
    assert _promised(0.09, 300, margin) <= found + 0.0075


def test_the_share_is_planned_at_the_end_of_its_interval_nearest_one_half():
    assert precision.planning_share(0.09, 300) == pytest.approx(0.1278, abs=1e-3)
    assert precision.planning_share(0.91, 300) == pytest.approx(1 - 0.1278, abs=1e-3)
    assert precision.planning_share(0.45, 300) == 0.5
    assert precision.planning_share(0.12, 8000) == pytest.approx(0.12, abs=0.01)


def test_an_older_record_plans_the_share_on_the_exploration_rows():
    """A record kept before ``share_rows`` existed: the share was read on the exploration rows,
    never on the sealed ones the groups count."""
    sealed = Sealed(method="random", rows=300)
    data = gpa_data(outcome_kind="binary", positive_class="yes", sealed=sealed)
    agg = Aggregates(n_a=150, n_b=150, p_a=0.09, p_b=0.09)
    assert agg.planned(0.09, data) == pytest.approx(precision.planning_share(0.09, 1200 - 300))
