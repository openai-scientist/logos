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


def test_a_word_among_the_numbers_of_an_outcome_makes_no_classes_of_it():
    """1228-185303-f408: "?" in 40 of 1,994 rows, and each number was read as a class of its own:
    the overview took 21 minutes and the study ended with no answer."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(600, 6)), columns=list("abcdef"))
    y = (frame.a + frame.b + rng.normal(size=600)).round(2)
    text = y.astype(str).where(np.arange(600) % 50 != 0, "?").rename("y")
    table = analyses.table_of(frame, frame, 5)
    made = analyses.beside(table, text, None, np.ones(600, bool), "all", {}, False)
    assert {a["outcome_kind"] for a in made} == {"number"}
    (groups,) = [a for a in made if a["key"] == "outcome_subgroups"]
    assert groups["n"] == 588 and groups["differ"] > len(groups["rows"]) == 50
    assert all(a["notes"][-1].startswith("12 rows hold a word") for a in made)
    # what the rows kept aside hold does not say how the others are read
    codes, rows = text.where(np.arange(600) < 300, None), np.arange(600) >= 300
    codes[rows] = [f"c{i % 4}" if i % 10 else str(i) for i in range(300)]
    made = analyses.beside(table, codes, None, rows, "exploration", {}, False)
    assert {(a["outcome_kind"], a["n"]) for a in made} == {("classes", 300)}


@pytest.mark.parametrize("cells, kind, n", [
    (pd.date_range("2020-01-01", periods=600), None, 600),
    (["V27", "E11", "I10"] * 180 + ["250", "401", "414"] * 20, "classes", 600),
    ([str(i % 50) for i in range(598)] + ["inf", "?"], "number", 598),
])  # fmt: skip
def test_only_an_outcome_of_numbers_is_read_as_numbers(cells, kind, n):
    """Dates became seconds, and codes that look like numbers left the other rows out unsaid."""
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(600, 3)), columns=list("abc"))
    y, table = pd.Series(cells, name="y"), analyses.table_of(frame, frame, 5)
    made = analyses.beside(table, y, None, np.ones(600, bool), "all", {}, False)
    assert {a["outcome_kind"] for a in made} == {kind or "date"}
    assert {a["n"] for a in made} == {n} and not any("failed" in a for a in made)


def test_an_outcome_of_many_classes_is_read_on_the_commonest_and_says_so():
    """Each class costs a search of its own: 89 of them took more than ten minutes."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(1200, 3)), columns=list("abc"))
    y = pd.Series([f"c{i % 60}" for i in range(1200)], name="y")
    table = analyses.table_of(frame, frame, 5)
    made = {
        a["key"]: a for a in analyses.beside(table, y, None, np.ones(1200, bool), "all", {}, False)
    }
    assert len(made["outcome_shape"]["rows"]) == 60
    crossed = made["outcome_two_columns"]
    assert len({r["class"] for r in crossed["rows"]}) == 30
    assert "30 commonest of the 60" in crossed["notes"][-1]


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


def test_a_plain_model_does_not_score_rows_of_a_unit_it_learnt_from():
    """Each village holds one outcome drawn at random: its name told the others of its rows."""
    rng = np.random.default_rng(0)
    village = np.repeat(np.arange(40), 15)
    x = pd.DataFrame({"village": [f"v{i}" for i in village], "x": rng.normal(size=N)})
    y = pd.Series(np.where(rng.random(40)[village] < 0.5, "yes", "no"), name="y")
    table = analyses.table_of(x, x, 5, {"village": "unit"})
    b = analyses._beside(table, y, "yes", np.ones(N, bool), "all", {})
    made = outcome.plain_model(b, False)
    scores = [r["model"] for r in made["rows"] if r["measure"] == "roc_auc"]
    assert np.mean(scores) < 0.75 and made["folds"] == "whole values of village drawn at random"
    assert any("rows of one village" in note for note in outcome.plain_model(b, True)["notes"])
