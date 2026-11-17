"""The published data card reads the table the recipe leaves: a word kept as an answer is a level,
and the card spells a level as the cleaned table does."""

import pandas as pd
from logos_engine.harness import Actor

from logos_dataset import derived, handoff
from logos_dataset.card import without_small_changes
from logos_dataset.workspace import put
from tests.support import prepared


def _prepared(folder, frame: pd.DataFrame):
    return prepared(folder, validation=False, primary=frame.to_csv(index=False).encode())


def _published(ws, column: str):
    return next(v for v in handoff._card(ws).variables if v.name == column)


def _variable(summary: dict, values: list[dict]) -> dict:
    return {"name": "y", "summary": summary, "values": values}


def _card_of(variable: dict) -> dict:
    return {"variables": [variable]}


def test_the_two_cards_of_a_cut_of_few_cells_do_not_give_the_cell_back_on_a_real_table(tmp_path):
    values = [*range(1, 1001), 99999]
    ctx, ws = _prepared(tmp_path, pd.DataFrame({"y": values, "x": values}))
    counted = {
        "rows": 1001,
        "columns": {"y": 1000},
        "statistics": {"y": {"mean": {"abs": 500.5, "negative": False}}},
    }
    steps = [{"kind": "set_invalid_missing", "column": "y", "cites": "a", "check_id": "c"}]
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "steps": steps}, Actor.code)
    put(ws, "pair_complete", counted, Actor.code)
    (kept,) = [v for v in derived.cleaned_card(ws)["variables"] if v["name"] == "y"]
    assert kept["summary"]["mean"] == 500.5  # positive control: the cleaned mean is there to hide
    hidden = _published(ws, "y")
    assert hidden.summary.mean is None and hidden.summary.n_valid is None


def test_a_level_whose_rows_moved_by_few_withholds_every_count_of_its_column():
    values = [{"value": "A", "count": 50}, {"value": "B", "count": 40}]
    moved = [{"value": "A", "count": 52}, {"value": "B", "count": 40}]
    summary = {"n_valid": 90, "n_missing": 0}
    (shown,) = without_small_changes(
        _card_of(_variable(summary, moved)), _card_of(_variable(summary, values)), 5
    )["variables"]
    assert [x["count"] for x in shown["values"]] == [None, None]
    assert shown["summary"]["n_valid"] is None
