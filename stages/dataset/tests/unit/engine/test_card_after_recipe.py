"""The published data card reads the table the recipe leaves: a word kept as an answer is a level,
and the card spells a level as the cleaned table does."""

import numpy as np
import pandas as pd
from logos_contract.artifacts import Variable
from logos_engine.harness import Actor

from logos_dataset import derived, handoff
from logos_dataset.card import _values_cell, after_recipe, without_small_changes
from logos_dataset.workspace import put
from tests.support import as_researcher, call, prepared

_WORD = "token_as_missing:None"


def _prepared(folder, frame: pd.DataFrame):
    return prepared(folder, validation=False, primary=frame.to_csv(index=False).encode())


def _disorder() -> pd.DataFrame:
    return pd.DataFrame({"disorder": ["None"] * 400 + ["Insomnia"] * 350 + ["Apnea"] * 250})


def _keep(ctx, ws) -> None:
    step = {"kind": "keep_word_as_level", "column": "disorder", "cites": _WORD, "codes": ["None"]}
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", **step)["ok"]


def _published(ws, column: str):
    return next(v for v in handoff._card(ws).variables if v.name == column)


def test_a_kept_word_is_a_level_of_the_published_card_and_no_missing_code(tmp_path):
    ctx, ws = _prepared(tmp_path, _disorder())
    assert _published(ws, "disorder").missing_values == ["None"]  # positive control
    _keep(ctx, ws)
    found = _published(ws, "disorder")
    assert found.missing_values == [] and found.missing_source is None
    assert [(x.value, x.count, x.missing) for x in found.values] == [
        ("None", 400, False),
        ("Insomnia", 350, False),
        ("Apnea", 250, False),
    ]


def _variable(summary: dict, values: list[dict]) -> dict:
    return {"name": "y", "summary": summary, "values": values}


def _card_of(variable: dict) -> dict:
    return {"variables": [variable]}


def _one_cell_cut() -> tuple[dict, dict]:
    """The card of a file and the card after a rule cut one cell: the mean of both and the filled
    rows of both give that cell back."""
    file_row = _variable({"n_valid": 1001, "n_missing": 0, "mean": 599.899, "max": 990.01}, [])
    cleaned = _variable({"n_valid": 1000, "n_missing": 1, "mean": 500.5, "max": 990.01}, [])
    return _card_of(file_row), _card_of(cleaned)


def test_a_column_the_recipe_changed_by_few_cells_shows_no_count_and_no_statistic():
    from_file, cleaned = _one_cell_cut()
    (shown,) = without_small_changes(cleaned, from_file, 5)["variables"]
    assert shown["summary"] == {
        "n_valid": None,
        "n_missing": None,
        "mean": None,
        "max": None,
    }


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


def test_a_cut_of_many_cells_keeps_its_counts_and_statistics():
    file_row = _variable({"n_valid": 1000, "n_missing": 0, "mean": 9.0}, [])
    after = _variable({"n_valid": 900, "n_missing": 100, "mean": 5.0}, [])
    (shown,) = without_small_changes(_card_of(after), _card_of(file_row), 5)["variables"]
    assert shown == after


def test_a_level_whose_rows_moved_by_few_withholds_every_count_of_its_column():
    values = [{"value": "A", "count": 50}, {"value": "B", "count": 40}]
    moved = [{"value": "A", "count": 52}, {"value": "B", "count": 40}]
    summary = {"n_valid": 90, "n_missing": 0}
    (shown,) = without_small_changes(
        _card_of(_variable(summary, moved)), _card_of(_variable(summary, values)), 5
    )["variables"]
    assert [x["count"] for x in shown["values"]] == [None, None]
    assert shown["summary"]["n_valid"] is None


def test_a_column_the_recipe_did_not_change_keeps_what_it_shows():
    row = _variable({"n_valid": 90, "n_missing": 0, "mean": 2.0}, [{"value": "A", "count": 3}])
    assert without_small_changes(_card_of(row), _card_of(row), 5) == _card_of(row)


def test_a_level_whose_count_is_withheld_is_not_called_small():
    """The largest level goes when the filled rows are withheld: it holds most of the rows."""
    values = [{"value": "A", "count": None}, {"value": "B", "count": 400}]
    variable = Variable.model_validate(
        {
            "name": "group",
            "position": 0,
            "type": "string",
            "measure": "nominal",
            "measure_source": "code",
            "values": values,
            "summary": {"n_valid": None, "n_missing": None},
        }
    )
    assert _values_cell(variable) == "A withheld; B 400"


def test_a_word_of_a_column_whose_levels_are_not_listed_lists_no_level_alone():
    """A card that lists one level makes every other level of the column unlisted."""
    entry = {"value": "None", "label": None, "count": 30, "missing": True}
    variable = {
        "name": "notes",
        "values": [entry],
        "missing_values": ["None"],
        "missing_source": "code",
    }
    steps = [{"kind": "keep_word_as_level", "column": "notes", "codes": ["None"]}]
    found = after_recipe({"variables": [variable]}, steps)["variables"][0]
    assert found["values"] == [] and found["missing_values"] == []


def test_the_card_spells_a_level_as_the_step_that_tidies_the_text_leaves_it():
    curly, straight = "Bachelor’s degree", "Bachelor's degree"
    values = [
        {"value": curly, "label": "Degree", "count": 40, "missing": False},
        {"value": straight, "label": None, "count": 10, "missing": False},
        {"value": "<3 levels below min_cell>", "label": None, "count": None, "missing": False},
        {"value": "Don’t know", "label": None, "count": None, "missing": True},
    ]
    variable = {"name": "edu", "values": values, "missing_values": ["Don’t know"]}
    steps = [{"kind": "normalise_text", "column": "edu", "codes": []}]
    found = after_recipe({"variables": [variable]}, steps)["variables"][0]
    assert found["values"][0] == {
        "value": straight,
        "label": "Degree",
        "count": 50,
        "missing": False,
    }
    assert [x["value"] for x in found["values"]][1:] == [
        "<3 levels below min_cell>",
        "Don't know",
    ]
    assert found["missing_values"] == ["Don't know"]
    other = after_recipe({"variables": [variable]}, [])["variables"][0]
    assert other["values"][0]["value"] == curly  # positive control: no step, no change


def test_a_merged_count_is_withheld_when_one_of_its_levels_is():
    values = [
        {"value": "a’b", "label": None, "count": 40, "missing": False},
        {"value": "a'b", "label": None, "count": None, "missing": False},
    ]
    variable = {"name": "c", "values": values, "missing_values": []}
    steps = [{"kind": "normalise_text", "column": "c", "codes": []}]
    found = after_recipe({"variables": [variable]}, steps)["variables"][0]
    assert [(x["value"], x["count"]) for x in found["values"]] == [("a'b", None)]


def _with_step(ctx, ws, column: str, code: str) -> None:
    """A recipe that makes ``code`` an empty cell of ``column``, and the counts it leaves."""
    step = {"kind": "set_missing_codes", "column": column, "cites": "c", "codes": [code]}
    put(ws, "cleaning_recipe", {"steps": [step]}, Actor.code)
    assert derived.refresh_split(ctx, ws) is None


def test_every_statistic_of_a_column_the_recipe_cut_reads_the_table_it_leaves(tmp_path):
    kept = pd.Series(np.random.default_rng(2).normal(50, 10, size=980).round(2))
    ctx, ws = _prepared(tmp_path, pd.DataFrame({"y": [*kept, *[999.0] * 20]}))
    assert _published(ws, "y").summary.max == 999  # positive control: the extreme of the file
    _with_step(ctx, ws, "y", "999")
    found = _published(ws, "y").summary
    assert (found.n_valid, found.n_missing) == (980, 20)
    assert found.max == float(f"{kept.max():.6g}") and found.min == float(f"{kept.min():.6g}")
    assert found.mean == float(f"{kept.mean():.6g}") and found.sd == float(f"{kept.std():.6g}")
    quartiles = np.percentile(kept, [25, 50, 75])
    assert [found.p25, found.median, found.p75] == [float(f"{q:.6g}") for q in quartiles]


def test_a_negative_extreme_of_the_cleaned_table_keeps_its_sign(tmp_path):
    kept = [-30.0, -10.0, 5.0, 25.0] * 200
    ctx, ws = _prepared(tmp_path, pd.DataFrame({"y": [*kept, *[999.0] * 20]}))
    _with_step(ctx, ws, "y", "999")
    found = _published(ws, "y").summary
    assert (found.min, found.max) == (-30.0, 25.0) and found.mean == -2.5


def test_a_column_the_recipe_left_too_few_numbers_shows_no_statistic(tmp_path):
    frame = pd.DataFrame({"y": [1.5, 2.5, 3.5] * 2 + [999.0] * 994})
    ctx, ws = _prepared(tmp_path, frame)
    assert _published(ws, "y").summary.max == 999  # positive control
    _with_step(ctx, ws, "y", "999")
    found = _published(ws, "y").summary
    assert [found.mean, found.sd, found.min, found.max] == [None] * 4


def test_a_level_the_recipe_emptied_leaves_the_card_and_the_levels_add_up(tmp_path):
    frame = pd.DataFrame({"group": ["A"] * 500 + ["B"] * 300 + ["X"] * 200})
    ctx, ws = _prepared(tmp_path, frame)
    assert [x.count for x in _published(ws, "group").values if not x.missing] == [500, 300, 200]
    _with_step(ctx, ws, "group", "X")
    found = _published(ws, "group")
    assert [(x.value, x.count) for x in found.values] == [("A", 500), ("B", 300)]
    assert found.summary.n_valid == 800


def test_counts_of_a_column_no_step_names_stay_those_of_the_file(tmp_path):
    frame = pd.DataFrame(
        {
            "group": ["A"] * 500 + ["B"] * 300 + ["X"] * 200,
            "y": [*[1.0, 2.0] * 450, *[999.0] * 100],
        }
    )
    ctx, ws = _prepared(tmp_path, frame)
    _with_step(ctx, ws, "group", "X")
    assert derived.cleaned_card(ws)["variables"][1]["summary"]["max"] == 999


def test_a_token_count_the_recipe_may_have_changed_is_withheld():
    variable = {
        "name": "tools",
        "type": "string",
        "kind": "multi_response",
        "flags": [],
        "values": [{"value": "git", "label": None, "count": 40, "missing": False}],
        "missing_values": [],
        "summary": {"n_valid": 50, "n_missing": 0},
    }
    counted = {"rows": 50, "columns": {"tools": 45}}
    step = {"kind": "set_missing_codes", "column": "tools", "codes": ["x"]}
    found = after_recipe({"variables": [variable]}, [step], counted)["variables"][0]
    assert found["values"][0]["count"] is None
    other = after_recipe({"variables": [variable]}, [], counted)["variables"][0]
    assert other["values"][0]["count"] == 40  # positive control: no step, the count stands


def test_the_merged_entry_says_how_many_levels_the_cleaned_table_still_hides():
    values = [
        {"value": "A", "label": "First", "count": 500, "missing": False},
        {"value": "X", "label": None, "count": 200, "missing": False},
        {"value": "<3 levels below min_cell>", "label": None, "count": None, "missing": False},
        {"value": "-9", "label": None, "count": 8, "missing": True},
    ]
    variable = {
        "name": "g",
        "type": "string",
        "kind": "single",
        "flags": [],
        "values": values,
        "missing_values": ["-9"],
        "summary": {"n_valid": 700, "n_missing": 8},
    }
    counted = {
        "rows": 708,
        "columns": {"g": 500},
        "level_rows": {"g": {"counts": {"A": 490, "X": 0}, "unlisted": 1}},
    }
    step = {"kind": "set_missing_codes", "column": "g", "codes": ["X"]}
    found = after_recipe({"variables": [variable]}, [step], counted)["variables"][0]
    assert [(x["value"], x["count"], x["missing"]) for x in found["values"]] == [
        ("A", 490, False),
        ("<1 levels below min_cell>", None, False),
        ("-9", 8, True),
    ]
    assert found["values"][0]["label"] == "First"
    counted["level_rows"]["g"]["unlisted"] = 0
    gone = after_recipe({"variables": [variable]}, [step], counted)["variables"][0]
    assert [x["value"] for x in gone["values"]] == ["A", "-9"]


def test_a_kept_word_goes_before_the_merged_entry_and_the_missing_codes():
    values = [
        {"value": "A", "label": None, "count": 50, "missing": False},
        {"value": "<2 levels below min_cell>", "label": None, "count": None, "missing": False},
        {"value": "None", "label": None, "count": 20, "missing": True},
        {"value": "NA", "label": None, "count": 9, "missing": True},
    ]
    variable = {"name": "c", "values": values, "missing_values": ["None", "NA"]}
    steps = [{"kind": "keep_word_as_level", "column": "c", "codes": ["None"]}]
    found = after_recipe({"variables": [variable]}, steps)["variables"][0]
    assert [x["value"] for x in found["values"]] == [
        "A",
        "None",
        "<2 levels below min_cell>",
        "NA",
    ]
    assert found["missing_values"] == ["NA"] and found["values"][1]["missing"] is False
