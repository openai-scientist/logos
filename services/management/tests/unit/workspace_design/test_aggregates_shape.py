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
        table = pd.DataFrame({"died": column, "ward": np.repeat(range(5), 2)})
        protocol = N(
            strategy=None,
            validation=N(group_by=["ward"]),
            decisions=N(outcome="died", groups=None, exposure=None, exposed=[]),
            data=N(outcome="died", outcome_kind="binary", positive_class="1"),
            question_type="estimate",
            features=[],
            adjust_for=[],
        )
        found = aggregates._compute(table, table, protocol)
        assert found["p_a"] == found["p_b"] == 0.3
        assert found["icc"] == 0 and found["units"] == 5  # the rows of a ward are read too


def test_groups_are_counted_where_the_column_that_names_them_has_a_blank_cell():
    """An Intake stores whole numbers with a blank as ``Int64``: the count stopped on them."""
    from types import SimpleNamespace as N

    from logos_design.model import RowFilter

    table = pd.DataFrame({"arm": pd.array([1, 1, 1, 2, 2, None], dtype="Int64"), "y": range(6)})
    groups = N(a=[RowFilter(column="arm", op="==", value=1)],
               b=[RowFilter(column="arm", op="!=", value=1)])  # fmt: skip
    protocol = N(
        strategy=None,
        validation=N(group_by=[]),
        decisions=N(outcome="y", groups=groups, exposure=None, exposed=[]),
        data=N(outcome="y", outcome_kind="continuous", positive_class=None),
        question_type="compare_groups",
        features=[],
        adjust_for=[],
    )
    found = aggregates._compute(table, table, protocol)
    assert (found["n_a"], found["n_b"]) == (3, 2)  # the blank is in neither


def test_rows_that_repeat_a_unit_are_planned_as_fewer_whatever_the_groups_show():
    """60 classes of 20: the plan promised a power of 1.00 where half the studies found it."""
    rng = np.random.default_rng(0)
    unit = pd.Series(np.repeat(np.arange(60), 20))
    alike = pd.Series(rng.normal(0, 0.3**0.5, 60)[unit] + rng.normal(0, 0.7**0.5, 1200))
    icc = aggregates._alike(alike, unit)
    assert 0.2 < icc < 0.4
    a = (unit < 30).to_numpy()
    nested = aggregates._repeats(0.3, unit, [a, ~a])
    assert nested == {"icc": 0.3, "units": 60, "design_effect": pytest_approx(1 + 19 * 0.3)}
    whole = aggregates._repeats(0.3, unit, [np.ones(1200, dtype=bool)])
    assert whole["design_effect"] == nested["design_effect"]
    apart = pd.Series(np.arange(1200))
    assert aggregates._alike(alike, apart) is None


def test_rows_in_an_order_nobody_declared_are_found_and_a_file_sorted_by_group_is_not():
    from management.workspace.design.run import _neighbours

    rng = np.random.default_rng(3)
    steps, path = rng.normal(size=1000), np.zeros(1000)
    for i in range(1, 1000):
        path[i] = 0.9 * path[i - 1] + steps[i]
    assert _neighbours(pd.Series(path)) > 0.5
    assert _neighbours(pd.Series(steps + 2 * (np.arange(1000) < 500))) == 0


async def test_a_count_that_breaks_leaves_the_plan_uncounted(monkeypatch):
    """Run 1226-080154-a793: a plan was recorded, then its count broke and the request failed."""
    from types import SimpleNamespace as N

    from management.workspace.design import service

    async def rows(*_):
        raise UnboundLocalError("numbers")

    monkeypatch.setattr(service, "filled", lambda _: N(protocol=None))
    monkeypatch.setattr(aggregates, "key_of", lambda _: "key")
    monkeypatch.setattr(aggregates.facts, "publication_rows", rows)
    design = N(aggregates={}, data=N(publication_id="p"))
    await aggregates.ensure(None, None, None, design, None)
