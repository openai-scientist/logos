"""The published data card reads the table the recipe leaves: a word kept as an answer is a level,
and the card spells a level as the cleaned table does."""

import pandas as pd

from logos_dataset import handoff
from logos_dataset.card import after_recipe
from tests.support import call, prepared

_WORD = "token_as_missing:disorder:None"


def _prepared(folder, frame: pd.DataFrame):
    return prepared(folder, validation=False, primary=frame.to_csv(index=False).encode())


def _disorder() -> pd.DataFrame:
    return pd.DataFrame({"disorder": ["None"] * 400 + ["Insomnia"] * 350 + ["Apnea"] * 250})


def _keep(ctx, ws) -> None:
    step = {"kind": "keep_word_as_level", "column": "disorder", "cites": _WORD, "codes": ["None"]}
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
