"""``table_one``: the covariates described by exposure group, and its passage through the output
firewall."""

import pandas as pd
import pytest

from logos_tables import firewall
from logos_tables.firewall import WITHHELD, screened_call
from logos_tables.ops import table_one

ARGS = {"exposure": "arm", "covariates": ["age", "site"], "min_cell": 5}


@pytest.fixture
def frame():
    # arm a: 10 rows, age -1..-10 (mean -5.5), site n x6 and s x4; arm b: 10 rows,
    # age 1..10, site n x5 and s x5; arm c: 3 rows, below the cell floor
    return pd.DataFrame(
        {
            "arm": ["a"] * 10 + ["b"] * 10 + ["c"] * 3,
            "age": [-float(i) for i in range(1, 11)] + [float(i) for i in range(1, 11)] + [9.0] * 3,
            "site": ["n"] * 6 + ["s"] * 4 + ["n"] * 5 + ["s"] * 5 + ["n"] * 3,
        }
    )


def by_label(answer):
    return {g["label"]: g for g in answer["table_one"]["groups"]}


def test_each_group_has_its_rows_the_mean_and_spread_of_a_number_and_the_shares_of_a_level(frame):
    groups = by_label(table_one(frame, ARGS))
    a = groups["a"]
    assert a["n"] == 10
    age, site = a["columns"]
    assert age["mean"] == {"abs": 5.5, "negative": True}
    assert age["sd"] == pytest.approx(3.0276503540974917)  # sample sd of 1..10
    assert [(v["label"], v["share"]) for v in site["levels"]] == [
        ("n", 0.6)
    ]  # site s has 4 rows: under the floor
    # the share carries its Wilson 95% interval: statsmodels proportion_confint(6, 10, "wilson")
    assert (site["levels"][0]["ci_low"], site["levels"][0]["ci_high"]) == pytest.approx(
        (0.31267376973365824, 0.8318196702937638)
    )
    assert groups["b"]["columns"][0]["mean"] == {"abs": 5.5, "negative": False}


def test_a_group_under_the_cell_floor_is_left_out_and_counted(frame):
    answer = table_one(frame, ARGS)["table_one"]
    assert sorted(by_label({"table_one": answer})) == ["a", "b"]
    assert answer["suppressed"] == 1
    # positive control: the group is there when the floor allows it
    assert "c" in by_label(table_one(frame, {**ARGS, "min_cell": 3}))


def test_quantiles_leave_only_for_a_group_at_the_statistics_floor_and_pass_the_firewall():
    # arm a: 12 rows; arm b: 7 rows, at the cell floor (5) but under the statistics floor (10);
    # arm c: 3 rows, under the cell floor
    rows = pd.DataFrame(
        {
            "arm": ["a"] * 12 + ["b"] * 7 + ["c"] * 3,
            "y": [float(i) for i in range(1, 13)] + [float(i) for i in range(1, 8)] + [9.0] * 3,
        }
    )
    args = {"exposure": "arm", "covariates": ["y"], "min_cell": 5}
    seen = screened_call(rows, "table_one", args)
    assert seen == table_one(rows, args)  # the quantiles are sizes and signs: the firewall passes
    groups = by_label(seen)
    assert sorted(groups) == ["a", "b"]
    quantiles = groups["a"]["columns"][0]["quantiles"]
    assert {k: v["abs"] for k, v in quantiles.items()} == pytest.approx(
        {"p5": 1.55, "p25": 3.75, "median": 6.5, "p75": 9.25, "p95": 11.45}  # numpy, 1..12
    )
    # the 7-row group gives its mean and spread and no quantile: its quartiles are one or two rows
    assert "quantiles" not in groups["b"]["columns"][0]
    assert groups["b"]["columns"][0]["mean"] == {"abs": 4.0, "negative": False}
    # positive control: the floor that lets the group's quantiles leave is twice min_cell
    low = table_one(rows, {**args, "min_cell": 3})
    assert "quantiles" in by_label(low)["b"]["columns"][0]
    # the histogram counts follow the same floors: a bin under min_cell rows, an empty one too, has
    # no count; the 7-row group has no bins
    assert "bins" not in groups["b"]["columns"][0]
    assert all(n is None for n in groups["a"]["columns"][0]["bins"]["counts"])  # 1 or 2 rows each
    two = pd.DataFrame({"arm": ["a"] * 12 + ["b"] * 12, "y": [1.0] * 6 + [5.0] * 6 + [3.0] * 12})
    bins = by_label(screened_call(two, "table_one", args))["a"]["columns"][0]["bins"]
    assert [n for n in bins["counts"] if n is not None] == [6, 6]  # the two full bins, ends open
    assert bins["counts"][0] == 6 and bins["counts"][-1] == 6


def test_the_firewall_passes_the_answer_and_stops_a_level_of_too_few_rows(frame, monkeypatch):
    seen = screened_call(frame, "table_one", ARGS)
    assert seen == table_one(frame, ARGS)
    # a level label that fewer than min_cell rows of the table have is not allowed, even when the
    # operation writes it
    rare = frame.assign(site=["rare"] * 2 + ["n"] * 21)
    leaking = {"table_one": {"groups": [{"label": "rare"}]}}
    monkeypatch.setitem(firewall._UNLISTED, "table_one", lambda _f, _a: leaking)
    assert screened_call(rare, "table_one", ARGS) == {"error": WITHHELD}
    # positive control: a level that enough rows have is allowed
    ok = {"table_one": {"groups": [{"label": "n"}]}}
    monkeypatch.setitem(firewall._UNLISTED, "table_one", lambda _f, _a: ok)
    assert screened_call(rare, "table_one", ARGS) == ok


def test_a_number_is_cut_in_tertiles_in_order_with_their_cut_points_and_passes_the_firewall():
    rows = pd.DataFrame({"x": [float(i) for i in range(1, 31)], "y": [-1.0] * 30})
    args = {"exposure": "x", "covariates": ["y"], "min_cell": 5}
    seen = screened_call(rows, "table_one", args)
    assert seen == table_one(rows, args)  # a cut point is a size and a sign, so it passes
    groups = seen["table_one"]["groups"]
    assert [g["label"] for g in groups] == ["low", "middle", "high"]
    cuts = [(g["above"], g["up_to"]) for g in groups]
    # tertile edges of 1..30: 10.67 and 20.33; the end groups are open
    assert cuts[0][0] is None and cuts[2][1] is None
    assert cuts[0][1] == cuts[1][0] and cuts[1][1] == cuts[2][0]
    assert cuts[0][1]["abs"] == pytest.approx(10.666666666666666)
    assert cuts[1][1]["abs"] == pytest.approx(20.333333333333332)
    assert groups[0]["columns"][0]["mean"] == {"abs": 1.0, "negative": True}
