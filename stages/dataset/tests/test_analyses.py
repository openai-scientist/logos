"""The analyses on every shape of table: none breaks, none leaves rows out without counting them,
and none calls chance a relation."""

import json

import numpy as np
import pandas as pd
import pytest

from logos_dataset import analyses

N = 600


def _rng() -> np.random.Generator:
    return np.random.default_rng(1)


def _words(rng) -> list[str]:
    said = ["good", "bad", "late", "order", "sent", "box", "red"]
    return [" ".join(rng.choice(said, 6)) + f" {i}" for i in range(N)]


def _shapes() -> dict[str, tuple[pd.DataFrame, str | None]]:
    rng = _rng()
    a, b = rng.normal(size=N), rng.choice(list("xyz"), N)
    days = pd.Series(pd.date_range("2020-01-01", periods=N).astype(str))
    gaps = pd.DataFrame(rng.normal(size=(N, 4)), columns=list("abcd"))
    gaps.loc[rng.random(N) < 0.3, "a"] = np.nan
    gaps["copy"] = gaps["b"] * 2
    return {
        "two classes": (pd.DataFrame({"a": a, "b": b, "y": rng.choice(["no", "yes"], N)}), "y"),
        "a number": (pd.DataFrame({"a": a, "b": b, "y": rng.normal(size=N)}), "y"),
        "three classes": (pd.DataFrame({"a": a, "b": b, "y": rng.choice(list("pqr"), N)}), "y"),
        "a scale": (pd.DataFrame({"a": a, "b": b, "y": rng.integers(1, 6, N)}), "y"),
        "a date": (pd.DataFrame({"a": a, "y": pd.date_range("2020-01-01", periods=N)}), "y"),
        "no outcome": (pd.DataFrame({"a": a, "b": b}), None),
        "dates and texts": (
            pd.DataFrame({"day": days, "id": [f"u{i}" for i in range(N)], "note": _words(rng),
                          "a": a, "y": rng.integers(0, 2, N)}), "y"),
        "gaps and copies": (gaps, None),
        "thirty rows": (pd.DataFrame({"a": a[:30], "b": b[:30], "y": (a[:30] > 0) * 1}), "y"),
        "one case": (pd.DataFrame({"a": a, "b": b, "y": (np.arange(N) < 1) * 1}), "y"),
        "nothing in it": (pd.DataFrame({"a": [None] * 50, "b": [1] * 50}), None),
    }  # fmt: skip


def _read(frame: pd.DataFrame, y: str | None, positive: str | None = None) -> dict[str, dict]:
    x = frame.drop(columns=[y] if y else [])
    table = analyses.table_of(x, x, 5)
    made = analyses.describe(table)
    if y:
        rows = np.ones(len(frame), dtype=bool)
        made += analyses.beside(table, frame[y], positive, rows, "all", {}, True)
    json.dumps(made, allow_nan=False)
    return {a["key"]: a for a in made}


@pytest.mark.parametrize("shape", list(_shapes()))
def test_every_shape_of_table_is_read_and_what_is_missing_says_why(shape: str):
    made = _read(*_shapes()[shape])
    for a in made.values():
        assert bool(a["rows"]) != bool(a["empty"]), a["key"]
        assert a["question"].endswith("?")


def test_the_groups_and_what_is_hidden_add_up_to_every_row():
    frame, _ = _shapes()["two classes"]
    frame = frame.assign(town=[f"t{i % 7}" if i > 2 else f"rare{i}" for i in range(N)])
    made = _read(frame, "y", "yes")
    by: dict[str, int] = {}
    for r in made["levels"]["rows"]:
        by[r["column"]] = by.get(r["column"], 0) + (r["count"] or 0)
    assert by["b"] == N
    # three towns of one row each are counted, never named; column by column, what is shown and
    # what is held back add up to every row
    held = made["levels"]["hidden"].get("by_column", {})
    for column, shown in by.items():
        assert shown + held.get(column, {}).get("rows", 0) == N, column
    assert held["town"]["groups"] >= 2
    assert "rare0" not in json.dumps(made)
    sizes = [r["n"] for r in made["outcome_by_group"]["rows"] if r["column"] == "b"]
    assert sum(sizes) == N


def test_a_class_named_as_text_is_found_among_numbers():
    frame, _ = _shapes()["two classes"]
    frame["y"] = (frame["y"] == "yes") * 1.0
    made = _read(frame, "y", "1")
    assert made["outcome_relations"]["counted"] == "1"
    whole = made["outcome_by_group"]["overall"][0]["value"]
    assert whole == pytest.approx(frame["y"].mean(), abs=1e-6)


def test_noise_is_neither_strong_nor_reversing_and_a_planted_turn_is():
    rng = _rng()
    n = 4000
    late = np.arange(n) >= n // 2
    turn = rng.normal(size=n)
    p = 1 / (1 + np.exp(-np.where(late, -2, 2) * turn))
    y = (rng.random(n) < p).astype(int)
    frame = pd.DataFrame({f"noise{i}": rng.normal(size=n) for i in range(8)} | {"turn": turn})
    made = _read(frame.assign(y=y), "y", "1")
    rows = {r["column"]: r for r in made["outcome_relations"]["rows"]}
    assert rows["turn"]["holds"] == "reverses"
    noise = [r for c, r in rows.items() if c != "turn"]
    assert all(r["strength"] < 0.1 for r in noise)
    # ten parts at 95% each: a side may be clear by chance, both sides almost never
    assert sum(r["holds"] == "reverses" for r in noise) <= 1


def test_few_cases_are_said_and_never_counted():
    frame = pd.DataFrame({"g": ["a"] * 300 + ["b"] * 300, "y": [1] * 2 + [0] * 299 + [1] * 299})
    made = _read(frame, "y", "1")
    few = [r for r in made["outcome_by_group"]["rows"] if r["group"] == "a"][0]
    assert few["value"] is None and few["few_cases"] == "fewer than 5"


def test_a_column_cleaned_into_numbers_keeps_every_value_in_its_shape():
    before = pd.DataFrame({"x": [str(i) for i in range(N)], "z": np.arange(N)})
    after = pd.DataFrame({"x": np.arange(N) * 1.0, "z": np.arange(N) * 1000.0, "new": range(N)})
    made = {a["key"]: a for a in analyses.describe(analyses.table_of(before, after, 5))}
    rows = made["distributions"]["rows"]
    for c, when in (("x", "after"), ("z", "before"), ("z", "after"), ("new", "after")):
        held = sum(r["count"] or 0 for r in rows if (r["column"], r["when"]) == (c, when))
        assert held + (made["distributions"]["hidden"] or {"rows": 0})["rows"] >= N, (c, when)


def test_two_columns_are_read_in_detail_on_demand():
    frame, _ = _shapes()["two classes"]
    x = frame.drop(columns="y")
    table = analyses.table_of(x, x, 5)
    made = analyses.pair(table, "a", "b")
    hidden = (made["hidden"] or {"rows": 0})["rows"]
    assert sum(r["count"] or 0 for r in made["rows"]) + hidden == N
    rows = np.ones(N, dtype=bool)
    beside = analyses.crossed(table, frame["y"], "yes", rows, "all", {}, "a", "b")
    assert beside["rows"] and beside["columns"] == ["a", "b"]


def test_the_lines_of_a_column_and_its_unlisted_rows_make_every_row():
    frame, _ = _shapes()["two classes"]
    frame = frame.assign(town=[f"t{i % 7}" if i > 2 else f"rare{i}" for i in range(N)])
    made = _read(frame, "y", "yes")["outcome_by_group"]
    held = made["hidden"].get("by_column", {})
    for column in {r["column"] for r in made["rows"]}:
        sizes = sum(r["n"] for r in made["rows"] if r["column"] == column)
        assert sizes + held.get(column, {}).get("unlisted_rows", 0) == N, column
    assert held["town"]["unlisted_rows"] == 3


def test_the_calendar_of_a_column_whose_day_comes_first():
    days = pd.Series(pd.date_range("2024-01-01", periods=12)).dt.strftime("%d/%m/%Y")
    x = pd.DataFrame({"day": list(days) * 10})
    table = analyses.table_of(x, x, 5, day_first={"day": True})
    (span,) = {a["key"]: a for a in analyses.describe(table)}["calendar"]["spans"]
    assert span["last"].startswith("2024-01-12")
    assert table.groups["day"].names[-1] == "2024-01-12"
