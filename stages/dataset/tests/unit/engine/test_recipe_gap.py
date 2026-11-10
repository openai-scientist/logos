"""The question about an unfinished cleaning recipe says, in words code writes, what is missing and
what the researcher should answer: the notes of the run hide when they use terms of the code."""

from __future__ import annotations

import pytest

from logos_dataset import items
from logos_dataset.engine import CONTRACT
from logos_dataset.workspace import put, put_anomalies
from tests.support import prepared

_CODE_WORDS = (
    "anomal",
    "cleaning_recipe",
    "recipe step",
    "set_missing_codes",
    "validity",
    "check:",
)


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path, validation=False)


def _rule_on(ws, column: str) -> None:
    put_anomalies(
        ws,
        [
            {
                "id": f"check:range:{column}",
                "kind": "validity",
                "columns": [column],
                "text": "t",
                "source": "code",
            }
        ],
    )


def _no_code_word(sentence: str) -> None:
    assert [w for w in _CODE_WORDS if w in sentence] == []


def test_a_recipe_with_nothing_missing_has_nothing_to_say(state):
    """Positive control of the tests below: the same table before anything goes wrong."""
    ctx, ws = state
    assert items.recipe_gap(ws) == ""


def test_a_value_that_breaks_a_rule_is_named_with_what_to_answer(state):
    ctx, ws = state
    _rule_on(ws, "Pay")
    sentence = items.recipe_gap(ws)
    assert "Pay" in sentence and "break a rule" in sentence and "Say whether" in sentence
    _no_code_word(sentence)


def test_a_step_that_no_longer_fits_is_named_with_what_to_answer(state):
    ctx, ws = state
    recipe = ws.get("cleaning_recipe")
    step = {"kind": "cast", "column": "Pay", "cites": "gone", "codes": [], "type": "float"}
    put(ws, "cleaning_recipe", {**recipe, "steps": [step]})
    sentence = items.recipe_gap(ws)
    assert "Pay" in sentence and "no longer fits" in sentence and "take it out" in sentence
    _no_code_word(sentence)


def test_a_cleaned_table_that_does_not_match_its_steps_says_to_send_the_stage_back(state):
    ctx, ws = state
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "replayed_hash": "another"})
    sentence = items.recipe_gap(ws)
    assert "does not match" in sentence and "Send the stage back" in sentence
    _no_code_word(sentence)


def test_the_cleaning_recipe_item_gives_this_sentence_to_the_question():
    item = next(i for i in CONTRACT if i.key == "cleaning_recipe")
    assert item.plain_gap is items.recipe_gap
