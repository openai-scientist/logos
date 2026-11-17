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
    assert groups["b"]["columns"][0]["mean"] == {"abs": 5.5, "negative": False}


def test_a_group_under_the_cell_floor_is_left_out_and_counted(frame):
    answer = table_one(frame, ARGS)["table_one"]
    assert sorted(by_label({"table_one": answer})) == ["a", "b"]
    assert answer["suppressed"] == 1
    # positive control: the group is there when the floor allows it
    assert "c" in by_label(table_one(frame, {**ARGS, "min_cell": 3}))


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
