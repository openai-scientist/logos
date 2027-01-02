"""The aggregates a package shows of the rows: no count under the disclosure minimum, a rare
level folded into "other", and the balance of two groups in standardized differences."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logos_execution.decide import Claimed, answer_of, decide
from logos_execution.evidence import registered
from logos_execution.family import if_blanks_differ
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
        validation=N(group_by=["unit"], group_together=False),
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


def test_the_standardized_difference_reads_a_number_and_a_category():
    a, b = pd.Series([1.0, 2, 3, 4]), pd.Series([2.0, 3, 4, 5])
    assert round(apart(a, b), 3) == round(-1 / np.sqrt(np.var([1, 2, 3, 4], ddof=1)), 3)
    assert apart(pd.Series(["x", "x", "y"]), pd.Series(["x", "x", "y"])) == 0


def _blank(values, sesoi, kind="continuous", blank=(134, 0), direction=None, tests=1, **plan):
    """What is said of the blank outcomes of A and B, for a comparison read by Welch's t, and the
    conclusion with the blanks filled by given averages."""
    from types import SimpleNamespace as N

    from logos_design.rules import comparison
    from logos_design.standard import CURRENT
    from scipy import stats

    protocol = _protocol(True)
    protocol.data.outcome_kind, protocol.validation.group_by = kind, []
    protocol.features, protocol.tables, protocol.standard = [], [], CURRENT
    protocol.adjust_for = plan.get("adjust_for", [])
    protocol.question = N(hypothesis={"direction": direction}, question_type="compare_groups")
    protocol.analysis = N(rule=comparison(
        sesoi=sesoi, higher_is_better=True, compared="A", reference="B", groups=True))  # fmt: skip

    def read(a, b):
        t = stats.ttest_ind(a, b, equal_var=False)
        ends = t.confidence_interval()
        ev = registered(np.mean(a) - np.mean(b), ends.low, ends.high, len(a) + len(b), df=t.df)
        each = [Claimed(key=str(k), design="d", member="h", rule=protocol.analysis.rule,
                        evidence=ev) for k in range(tests)]  # fmt: skip
        return ev, decide(each, within={"d": "holm"}, family=None, level="exploration")[0]

    a, b = values
    y = pd.Series([*a, *[None] * blank[0], *b, *[None] * blank[1]], dtype=float)
    table = pd.DataFrame({"arm": ["a"] * (len(a) + blank[0]) + ["b"] * (len(b) + blank[1]),
                          "age": 1.0, "y": y})  # fmt: skip
    if kind == "binary":
        table["y"] = y.map({1.0: "yes", 0.0: "no"})
    rows = describe(protocol, table, rows_total=len(table), rows_sealed=0, min_rows=10,
                    part="development")  # fmt: skip
    evidence, decision = read(a, b)

    def filled(*averages):
        sides = [np.concatenate([v, np.full(n, x)])
                 for v, n, x in zip(values, blank, averages, strict=True)]  # fmt: skip
        d = read(*sides)[1]
        return d.conclusion, answer_of(d, protocol)

    return if_blanks_differ(protocol, N(evidence=evidence), decision, rows), filled


def _yes(n, share):
    return np.r_[np.ones(round(n * share)), np.zeros(n - round(n * share))]


def test_what_blank_outcomes_would_have_to_be_is_said_beside_what_the_known_ones_are():
    """1228-112319-faef: 134 unknown tips, all of the new buttons. The report said the answer
    could turn if each were 68.89, and not that it turns at about 11 where 95% are under 8."""
    rng = np.random.default_rng(4)
    tips = rng.gamma(1.0, 2.4, 5873), rng.gamma(1.0, 2.4, 5993)
    (said,), filled = _blank(tips, 0.3)
    assert said.startswith("134 rows of A have no outcome.")
    above = float(said.split("above about ")[1].split()[0])
    assert "the answer would then be: yes" in said and "as wide as it is now" in said
    assert filled(above - 1, 0) == filled(2.4, 0) != filled(above + 1, 0)
    assert "of the 5,873 known ones is 2.37; 90 in 100 single rows lie from" in said


def test_a_group_with_too_few_blanks_to_show_does_not_hide_the_others():
    """1229-002755-00fa: 56 unknown prices beside one said nothing at all, so the assistant made
    up its own bounds and the review took the answer back for them."""
    rng = np.random.default_rng(5)
    prices = rng.gamma(2.0, 200.0, 6900), rng.gamma(2.0, 200.0, 6900)
    (said,), filled = _blank(prices, 30, blank=(56, 1))
    # 56 beside a total of 57 would give the one away
    assert said.startswith("57 rows have no outcome, most of them of A")
    assert "56" not in said and " 1 rows" not in said
    a, b = (float(x.split()[0].replace(",", "")) for x in
            (said.split("above about ")[1], said.split("below about ")[1]))  # fmt: skip
    # each group is given the most it could have: never said to hold where it could turn
    assert filled(a, b) == filled(400, 400) != filled(a * 1.4, 0)
    assert _blank(prices, 30, blank=(5, 3))[0] == []


def test_a_few_blanks_in_a_small_group_are_not_said_to_change_nothing():
    (said,), filled = _blank((_yes(400, 0.4), _yes(60, 0.7)), 0.02, "binary", (60, 9))
    assert filled(1, 0) != filled(0.4, 0.7) and "No value they could have" not in said


def test_blanks_in_both_groups_move_together_and_a_share_stops_at_none_and_all():
    # one group alone could not change it; both can
    (said,), filled = _blank((_yes(2000, 0.42), _yes(2000, 0.32)), 0.02, "binary", (130, 130))
    low, high = said.split("below about ")[1].split("above about ")
    a, b = (float(x.split("%")[0]) / 100 for x in (low, high))
    assert filled(a + 0.04, b - 0.04) == filled(0.42, 0.32) != filled(a - 0.04, b + 0.04)
    assert "in A and above about" in said
    (said,), _ = _blank((_yes(3000, 0.5), _yes(3000, 0.2)), 0.05, "binary", (60, 0))
    assert "No value they could have would change the conclusion" in said


def test_a_change_of_the_answer_to_the_hypothesis_is_a_change_too():
    rng = np.random.default_rng(7)
    lower = [v - v.mean() + at for v, at in zip(rng.normal(0, 2, (2, 600)), (4.3, 5), strict=True)]
    (said,), filled = _blank(lower, 0.5, blank=(100, 0), direction="decrease")
    below = float(said.split("below about ")[1].split()[0])
    assert filled(4.3, 0)[1] == "more_unclear_size" and filled(below - 0.3, 0)[1] == "yes"


def test_nothing_is_said_of_blank_outcomes_where_the_number_would_be_wrong():
    rng = np.random.default_rng(6)
    same = rng.normal(0, 1, 60), rng.normal(0, 1, 60)
    assert _blank(same, 0.1)[0] == []  # open already
    clear = rng.normal(1, 1, 900), rng.normal(0, 1, 900)
    assert _blank(clear, 0.1)[0] and not _blank(clear, 0.1, adjust_for=["age"])[0]
    assert not _blank((_yes(200, 0.015), _yes(200, 0.5)), 0.05, "binary")[0]  # three people
    # one of several read together is judged as it was read, not as if it stood alone
    edge = rng.normal(0, 1, 400), rng.normal(0, 1, 400)
    edge = edge[0] - edge[0].mean() + 0.15, edge[1] - edge[1].mean()
    assert _blank(edge, None)[0] and not _blank(edge, None, tests=8)[0]
