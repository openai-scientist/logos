"""The analyses on every shape of table: none breaks, none leaves rows out without counting them,
and none calls chance a relation."""

import json

import numpy as np
import pandas as pd
import pytest

from logos_dataset import analyses
from logos_dataset.analyses import outcome

N = 600


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch):
    """What the mining methods find is read in test_mining: here only that they answer."""
    few = {"nulls": 5, "component_nulls": 19, "resamples": 5, "k_max": 3}
    monkeypatch.setattr(analyses, "MINING", analyses.MINING.model_copy(update=few))
    monkeypatch.setattr(outcome, "SUBGROUPS", outcome.SUBGROUPS.model_copy(update=few))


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


def _beside(frame: pd.DataFrame, positive: str | None = None) -> dict[str, dict]:
    """The analyses that read the outcome ``y``."""
    x, rows = frame.drop(columns="y"), np.ones(len(frame), dtype=bool)
    made = analyses.beside(analyses.table_of(x, x, 5), frame["y"], positive, rows, "all", {}, True)
    json.dumps(made, allow_nan=False)
    return {a["key"]: a for a in made}


def _described(frame: pd.DataFrame) -> dict[str, dict]:
    """The analyses of a table with no outcome."""
    made = analyses.describe(analyses.table_of(frame, frame, 5))
    json.dumps(made, allow_nan=False)
    return {a["key"]: a for a in made}


@pytest.mark.parametrize("shape", list(_shapes()))
def test_every_shape_of_table_is_read_and_what_is_missing_says_why(shape: str):
    frame, y = _shapes()[shape]
    made = _described(frame.drop(columns="y")) | _beside(frame) if y else _described(frame)
    for a in made.values():
        assert "failed" not in a, a["empty"]
        assert bool(a["rows"]) != bool(a["empty"]), a["key"]
        assert a["question"].endswith("?")


def test_the_groups_and_what_is_hidden_add_up_to_every_row():
    frame, _ = _shapes()["two classes"]
    frame = frame.assign(town=[f"t{i % 7}" if i > 2 else f"rare{i}" for i in range(N)])
    made = _described(frame.drop(columns="y")) | _beside(frame, "yes")
    by: dict[str, int] = {}
    for r in made["levels"]["rows"]:
        by[r["column"]] = by.get(r["column"], 0) + (r["count"] or 0)
    assert by["b"] == N
    # three towns of one row each are counted, never named; column by column, what is shown and
    # what is held back add up to every row
    held = made["levels"]["hidden"].get("by_column", {})
    for column, shown in by.items():
        assert shown + held.get(column, {}).get("rows", 0) == N, column
    # only the small ones are held back, though the total less the shown gives them back
    assert held["town"] == {"rows": 3, "groups": 3}
    assert "rare0" not in json.dumps(made)
    sizes = [r["n"] for r in made["outcome_by_group"]["rows"] if r["column"] == "b"]
    assert sum(sizes) == N


def test_noise_is_neither_strong_nor_reversing_and_a_planted_turn_is():
    rng = _rng()
    n = 4000
    late = np.arange(n) >= n // 2
    turn = rng.normal(size=n)
    p = 1 / (1 + np.exp(-np.where(late, -2, 2) * turn))
    y = (rng.random(n) < p).astype(int)
    frame = pd.DataFrame({f"noise{i}": rng.normal(size=n) for i in range(8)} | {"turn": turn})
    made = _beside(frame.assign(y=y), "1")
    rows = {r["column"]: r for r in made["outcome_relations"]["rows"]}
    assert rows["turn"]["holds"] == "reverses"
    noise = [r for c, r in rows.items() if c != "turn"]
    assert all(r["strength"] < 0.1 for r in noise)
    # ten parts at 95% each: a side may be clear by chance, both sides almost never
    assert sum(r["holds"] == "reverses" for r in noise) <= 1
