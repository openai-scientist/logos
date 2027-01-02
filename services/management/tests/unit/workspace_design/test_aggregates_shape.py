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
            validation=N(group_by=["ward"], group_together=False),
            decisions=N(
                outcome="died",
                groups=None,
                exposure=None,
                exposed=[],
                subgroups=[],
                rival_checks=[],
            ),  # fmt: skip
            question=N(hypothesis=None),
            data=N(outcome="died", outcome_kind="binary", positive_class="1"),
            question_type="estimate",
            features=[],
            adjust_for=[],
        )
        found = aggregates._compute(table, table, protocol)
        assert found["p_a"] == found["p_b"] == 0.3
        assert found["icc"] == 0 and found["units"] == 5  # the rows of a ward are read too


def test_the_rows_a_check_leaves_out_are_counted_among_those_the_main_number_reads():
    """A blank price is out of the comparison already: "price above 0" left out nothing more."""
    from types import SimpleNamespace as N

    from logos_design.model import RowFilter

    table = pd.DataFrame({"price": [5.0, None, 7.0, 900.0, 6.0, 8.0], "kind": list("aaabbc")})
    side = lambda v: [RowFilter(column="kind", op="==", value=v)]  # noqa: E731
    checks = [("price", ">", 0), ("price", "<", 100), ("kind", "!=", "c")]
    asked = [{"check": {"kind": "restrict", "filter": {"column": c, "op": o, "value": v}}}
             for c, o, v in checks]  # fmt: skip
    doubt = N(id="finding-1", rows=[[RowFilter(column="price", op=">", value=800)]])
    protocol = N(
        strategy=None, validation=N(group_by=[]), question_type="compare_groups", features=[],
        data=N(outcome="price", outcome_kind="continuous", positive_class=None, columns=[],
               limitations=[doubt, N(id="finding-2", rows=None)]),
        adjust_for=[],
        question=N(hypothesis={"rivals": asked}), only_beside=[],
        decisions=N(outcome="price", groups=N(a=side("a"), b=side("b")), exposure=None,
                    exposed=["kind"], variables=[], subgroups=[], rival_checks=[]),
    )  # fmt: skip
    found = aggregates._compute(table, table, protocol)
    assert list(found["left_out"].values()) == [[0, 4], [1, 4], [0, 4]]
    # and among the rows a doubt is about: only the second check takes the price of 900 out
    assert [list(x.values()) for x in found["in_doubt"].values()] == [[[0, 1], [1, 1], [0, 1]]]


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


def test_the_reviewer_reads_the_spread_of_the_outcome_and_no_number_of_a_group():
    """One wrong value of 9999 can make a mean difference: the reviewer sees that it is there. How
    the groups differ, and what the sealed rows hold, it never does."""
    import json
    from types import SimpleNamespace as N

    from logos_design.model import Groups

    from management.workspace.design import critic

    arm = np.tile(["new", "old"], 100)
    days = np.where(arm == "new", 41.137, 17.259) + np.arange(200) * 0.0137
    days[0] = 9999.0  # an exploration row
    days[199] = 77777.0  # a sealed row
    whole = pd.DataFrame({"arm": arm, "days": days, "age": np.arange(200) % 60})
    groups = Groups.model_validate({
        "a": [{"column": "arm", "op": "==", "value": "new"}],
        "b": [{"column": "arm", "op": "==", "value": "old"}], "a_label": "New", "b_label": "Old",
    })  # fmt: skip
    protocol = N(
        strategy=N(part="sealed_part"), validation=N(group_by=[]),
        decisions=N(outcome="days", groups=groups, exposure=None, exposed=["arm"],
                    variables=[], subgroups=[], rival_checks=[]),
        data=N(outcome="days", outcome_kind="continuous", positive_class=None, columns=[],
               limitations=[]),
        question_type="compare_groups", features=["arm", "age"], adjust_for=["age"], only_beside=[],
        question=N(hypothesis=None),
    )  # fmt: skip
    explore = whole.iloc[:160]
    counted = aggregates._compute(whole, explore, protocol)
    seen = {"check": "agent:valid_range", "columns": ["days"],
            "statistics": {"low": 0, "high": 365},
            "counts": {"n_rows": 160, "n_outside": 1}}  # fmt: skip
    shown = {
        "groups": {k: counted[k] for k in critic.COUNTED if k in counted},
        "outcome": critic._spread(counted, [seen], "days"),
    }
    outcome = shown["outcome"]
    assert outcome["highest"] == 9999 and outcome["median"] == explore.days.median()
    assert outcome["outside_range"] == 1 and outcome["range"] == {"low": 0, "high": 365}
    held = json.dumps(shown)
    by_arm = explore.groupby("arm").days
    for number in [*by_arm.mean(), *by_arm.std(), *by_arm.median(), 77777.0]:
        assert f"{number:.4g}" not in held and str(round(float(number), 6)) not in held
    assert "days" not in json.dumps(shown["groups"].get("balance"))


def test_missing_values_of_a_prediction_are_counted_on_every_row():
    """Models are fitted on the rows outside the kept ones, so what is missing there counts."""
    from types import SimpleNamespace as N

    whole = pd.DataFrame({"hours": [None, None, 3.0, 4.0], "score": [1.0, 2.0, 3.0, 4.0]})
    protocol = N(
        decisions=N(groups=None, exposed=[], subgroups=[], rival_checks=[]),
        question_type="predict",
        features=["hours"],
        adjust_for=[],
        models=None,
        strategy=N(part="sealed_part"),
        question=N(hypothesis=None),
    )
    explore, answered = whole.iloc[:2], whole.iloc[2:]

    def share():
        facts = aggregates._plan_facts(protocol, whole, answered, explore, "score", "sealed_part")
        return facts["missing"]["hours"]

    assert share() == 0.5
    protocol.decisions.subgroups = [N(column="hours")]  # how many values, on the rows answered on
    facts = aggregates._plan_facts(protocol, whole, answered, explore, "score", "sealed_part")
    assert facts["subgroup_levels"] == {"hours": 2}
    protocol.question_type = "estimate"
    assert share() == 0.0
