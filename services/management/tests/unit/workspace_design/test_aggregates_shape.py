"""The shape of the outcome the power step simulates from: quantiles of the exploration rows,
pooled, with the spread of the rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from management.workspace.design import aggregates


def test_few_rows_keep_their_spread_in_the_quantiles():
    rows = pd.Series(np.random.default_rng(0).normal(size=10))
    sd = float(rows.std(ddof=1))
    k = len(rows)
    raw = rows.quantile((np.arange(k) + 0.5) / k).to_numpy()
    assert np.std(raw, ddof=1) < 0.9 * sd  # midpoint quantiles pull the tails in
    shaped = np.array(aggregates._shaped(raw, sd))
    assert np.std(shaped, ddof=1) == pytest_approx(sd)
    assert shaped.mean() == pytest_approx(raw.mean())


def pytest_approx(value):
    import pytest

    return pytest.approx(value, rel=1e-4)


def test_a_class_written_as_text_is_found_in_a_column_of_numbers():
    """A binary outcome of 0 and 1 with the class "1" had a rate of 0 in both groups."""
    from types import SimpleNamespace as N

    rows = pd.DataFrame({"died": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]})
    for column in (rows.died, rows.died.astype(float), rows.died.astype("Int64")):
        table = pd.DataFrame({"died": column})
        protocol = N(
            strategy=None,
            decisions=N(outcome="died", groups=None),
            data=N(outcome="died", outcome_kind="binary", positive_class="1"),
            question_type="estimate",
            features=[],
            adjust_for=[],
        )
        found = aggregates._compute(table, table, protocol)
        assert found["p_a"] == found["p_b"] == 0.3


def test_missing_values_of_a_prediction_are_counted_on_every_row():
    """Models are fitted on the rows outside the kept ones, so what is missing there counts."""
    from types import SimpleNamespace as N

    whole = pd.DataFrame({"hours": [None, None, 3.0, 4.0], "score": [1.0, 2.0, 3.0, 4.0]})
    protocol = N(
        decisions=N(groups=None, declared_subgroups=[]),
        question_type="predict",
        features=["hours"],
        adjust_for=[],
        models=None,
    )
    explore, answered = whole.iloc[:2], whole.iloc[2:]

    def share():
        facts = aggregates._plan_facts(protocol, whole, answered, explore, "score", "sealed_part")
        return facts["missing"]["hours"]

    assert share() == 0.5
    protocol.question_type = "estimate"
    assert share() == 0.0
