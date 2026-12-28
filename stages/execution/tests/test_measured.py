"""The aggregates a package shows of the rows: no count under the disclosure minimum, a rare
level folded into "other", and the balance of two groups in standardized differences."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logos_execution.measured import apart, describe


def _protocol(groups: bool):
    from types import SimpleNamespace as N

    from logos_design.model import RowFilter

    g = N(a=[RowFilter(column="arm", op="==", value="a")],
          b=[RowFilter(column="arm", op="==", value="b")], a_label="A", b_label="B")  # fmt: skip
    return N(
        decisions=N(outcome="y", groups=g if groups else None, own_methods=[]),
        data=N(outcome="y", outcome_kind="binary", positive_class="yes",
               constrained=lambda kind: []),  # fmt: skip
        validation=N(group_by=["unit"]),
        features=["age", "town"],
        adjust_for=[],
        tables=[N(rows=["age", "town"])],
        question_type="compare_groups",
    )


def _table(n=400):
    rng = np.random.default_rng(1)
    town = np.where(rng.random(n) < 0.98, "big", "tiny")  # "tiny": too few rows to show
    return pd.DataFrame({
        "arm": np.where(np.arange(n) % 2, "a", "b"), "unit": np.arange(n) // 4,
        "age": rng.normal(40, 10, n), "town": town,
        "y": np.where(rng.random(n) < 0.3, "yes", "no"),
    })  # fmt: skip


def test_no_count_under_the_minimum_and_two_groups_side_by_side():
    table = _table()
    table.loc[:4, "y"] = None
    found = describe(_protocol(True), table, rows_total=600, rows_sealed=200, min_rows=10,
                     part="development")  # fmt: skip
    assert found["rows"] == 395 and found["units"] == 99  # unit 0 lost its four rows
    steps = {s["step"]: s for s in found["flow"]}
    assert steps["other_part"]["dropped"] == 200
    assert steps["outcome_missing"]["dropped"] is None  # five rows: under the minimum
    town = next(c for c in found["columns"] if c["column"] == "town")
    assert [x["level"] for x in town["levels"]] == ["big"]  # the rare level is not shown alone
    assert set(town["groups"]) == {"A", "B"} and town["apart"] is not None
    assert {g["group"] for g in found["outcome"]} == {"A", "B"}


def test_groups_with_nothing_adjusted_are_described_by_the_columns_the_plan_names():
    p = _protocol(True)
    p.features = []
    found = describe(p, _table(), rows_total=400, rows_sealed=0, min_rows=10, part="sealed")
    assert [c["column"] for c in found["columns"]] == ["age", "town"]


def test_groups_cut_at_a_size_given_as_text_are_described():
    """The harness reads "50" as the number it writes; here it lost a run that had ended well."""
    from logos_design.model import RowFilter

    p = _protocol(True)
    p.decisions.groups.a = [RowFilter(column="unit", op="<", value="50")]
    p.decisions.groups.b = [RowFilter(column="unit", op=">=", value="50")]
    found = describe(p, _table(), rows_total=400, rows_sealed=0, min_rows=10, part="sealed")
    assert [g["n"] for g in found["outcome"]] == [200, 200]


def test_the_standardized_difference_reads_a_number_and_a_category():
    a, b = pd.Series([1.0, 2, 3, 4]), pd.Series([2.0, 3, 4, 5])
    assert round(apart(a, b), 3) == round(-1 / np.sqrt(np.var([1, 2, 3, 4], ddof=1)), 3)
    assert apart(pd.Series(["x", "x", "y"]), pd.Series(["x", "x", "y"])) == 0
