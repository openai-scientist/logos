import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.screening import CHECKS, screening
from logos_tables.screening import registry as registry_module
from tests.screening_args import build

SHAPE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)["shape"]
SHAPE_TABLE = pd.DataFrame(SHAPE["table"])
SHAPE_NUMERIC = ["inflated", "overdispersed", "capped", "heaped", "plain", "likert"]
SINGLE = ("zero_inflation", "floor_ceiling", "rounding", "rare_event")
RELATION = [c.id for c in CHECKS if not c.reads_outcome and not c.own_column]


def related_table() -> pd.DataFrame:
    """A table in which the outcome y is tied to every other column by construction: other columns
    reproduce it, a mask follows it, an exposure is decided by it, and it steps along the file."""
    rng = np.random.default_rng(21)
    n = 900
    x = rng.normal(size=n)
    w = rng.normal(size=n) + np.where(np.arange(n) < n / 2, 0.0, 2.0)
    y = x + w
    frame = pd.DataFrame({"x": x, "w": w, "y": y, "t": (y > 1).astype(float)})
    frame["z"] = rng.normal(size=n)
    frame.loc[y > 1.5, "z"] = np.nan
    frame.loc[frame.index[:40], "y"] = np.nan
    return frame


def related_call(**more) -> dict:
    return build(
        numeric=["x", "w", "y", "t", "z"],
        positivity=[{"exposure": "t", "covariates": ["y", "x"]}],
        missing_share_max=0.5,
        **more,
    )


def findings(frame: pd.DataFrame, call: dict, ids) -> list[dict]:
    answer = screening(frame, call)["screening"]
    return [f for f in answer["findings"] if f["check_id"] in ids]


def test_a_column_of_too_many_levels_for_the_leakage_check_is_named_as_not_judged():
    rng = np.random.default_rng(8)
    y = rng.choice(list("ab"), 600)
    frame = pd.DataFrame(
        {
            "y": y,
            "copy": [f"{v}{i % 60}" for i, v in enumerate(y)],  # 120 levels that give y away
            "few": rng.choice(list("pq"), 600),
        }
    )
    answer = screening(frame, build(outcomes=["y"], leakage_association=0.9))["screening"]
    skipped = [s for s in answer["not_applicable"] if s["check_id"] == "leakage"]
    assert skipped == [{"check_id": "leakage", "columns": ["y", "copy"], "reason": "many_levels"}]
    assert not [f for f in answer["findings"] if f["check_id"] == "leakage"]


def test_a_date_or_an_identifier_is_named_as_not_read_by_the_leakage_check():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(
        {
            "y": rng.choice(list("ab"), 600),
            "when": pd.date_range("2020-01-01", periods=600).astype(str),
            "person": [f"p{i}" for i in range(600)],
            "few": rng.choice(list("pq"), 600),
        }
    )
    aside = build(outcomes=["y"], dates=["when"], identifiers=["person"])
    answer = screening(frame, aside)["screening"]
    named = {"check_id": "leakage", "columns": ["y", "when", "person"], "reason": "not_read"}
    assert named in answer["not_applicable"]
    plain = screening(frame[["y", "few"]], build(outcomes=["y"]))["screening"]  # positive control
    assert not [s for s in plain["not_applicable"] if s["check_id"] == "leakage"]


def test_an_outcome_piled_at_its_ceiling_has_a_finding_on_that_column():
    call = build(numeric=SHAPE_NUMERIC, outcomes=["capped"])
    [hit] = [
        f
        for f in findings(SHAPE_TABLE, call, ["floor_ceiling"])
        if f["statistic"]["name"] == "ceiling_share" and f["columns"] == ["capped"]
    ]
    assert hit["statistic"]["value"] == pytest.approx(SHAPE["ceiling_share"], abs=1e-6)


def test_each_check_of_one_column_reads_an_outcome_as_it_reads_any_column():
    outcomes = ["inflated", "capped", "heaped", "event"]
    plain = findings(SHAPE_TABLE, build(numeric=SHAPE_NUMERIC), SINGLE)
    named = findings(SHAPE_TABLE, build(numeric=SHAPE_NUMERIC, outcomes=outcomes), SINGLE)
    assert named == plain
    assert {c for f in named for c in f["columns"]} >= set(outcomes)
    answer = screening(SHAPE_TABLE, build(numeric=SHAPE_NUMERIC, outcomes=outcomes))["screening"]
    assert {"column": "inflated", "kind": "zero_inflated"} in answer["shapes"]


def test_the_sparse_levels_of_an_outcome_are_read_as_those_of_any_column():
    plain = findings(SHAPE_TABLE, build(numeric=SHAPE_NUMERIC), ["sparse_levels"])
    assert [f["columns"] for f in plain] == [["level"]]  # the table does have a sparse column
    named = findings(
        SHAPE_TABLE, build(numeric=SHAPE_NUMERIC, outcomes=["level"]), ["sparse_levels"]
    )
    assert named == plain


def test_the_missing_share_of_an_outcome_is_read_as_that_of_any_column():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
    frame.loc[frame.index[:180], "y"] = np.nan  # 60% of the outcome is missing
    call = build(numeric=["x", "y"], missing_share_max=0.5)
    plain = findings(frame, call, ["value_completeness"])
    assert [f["columns"] for f in plain] == [["y"]]  # positive control: the finding is there
    named = findings(frame, {**call, "outcomes": ["y"]}, ["value_completeness"])
    assert named == plain
    enough = findings(
        frame, {**call, "outcomes": ["y"], "missing_share_max": 0.7}, ["value_completeness"]
    )
    assert enough == []


def test_the_missing_share_of_an_outcome_leaves_no_value_of_it():
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan] * 40})
    call = build(numeric=["y"], outcomes=["y"], missing_share_max=0.4, min_cell=5)
    [hit] = findings(frame, call, ["value_completeness"])
    assert hit["counts"] == {"n_missing": 120, "n_rows": 240}
    assert hit["statistic"] == {"name": "missing_share", "value": 0.5}


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.id)
def test_a_check_sees_an_outcome_as_its_kind_allows(monkeypatch, check):
    seen = {}

    def spy(table):
        seen["y"] = table.frame["y"].copy()
        return []

    monkeypatch.setattr(registry_module, "CHECKS", (replace(check, run=spy),))
    frame = related_table()
    screening(frame, related_call(outcomes=["y"]))
    if check.reads_outcome or check.own_column:
        assert seen["y"].nunique() > 1
    else:
        assert set(seen["y"].dropna()) == {1.0}
    assert seen["y"].isna().sum() == 40  # the mask of the outcome reaches every check


def test_no_relation_check_changes_when_the_values_of_an_outcome_change():
    frame = related_table()
    rng = np.random.default_rng(22)
    filled = frame["y"].notna()
    other = frame.copy()
    other.loc[filled, "y"] = rng.permutation(frame.loc[filled, "y"].to_numpy()) * -7 + 3
    call = related_call(outcomes=["y"])
    assert findings(frame, call, RELATION) == findings(other, call, RELATION)


@pytest.mark.parametrize("check_id", ["missing_model", "positivity", "linear_combination", "drift"])
def test_the_relation_of_an_outcome_is_there_to_find_when_it_is_not_named(check_id):
    # positive control of the rule above: the same table without the rule relates y to the others
    frame = related_table()
    open_view = findings(frame, related_call(), [check_id])
    assert any("y" in f["columns"] for f in open_view)
    blind = findings(frame, related_call(outcomes=["y"]), [check_id])
    named = [c for f in blind for c in f["columns"]]
    if check_id == "missing_model":
        # the mask of y may be a target; its values are never a predictor
        assert not any("y" in f["columns"][1:] for f in blind)
    else:
        assert "y" not in named
