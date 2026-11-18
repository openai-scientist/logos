"""A word read as missing is one decision, however many columns hold it: code settles the columns
where nothing makes it an answer, and the researcher is asked once about the rest."""

from __future__ import annotations

import pandas as pd
from logos_contract.actions import Level

from logos_dataset import items, words
from logos_dataset.tools import ACTIONS
from tests.support import as_researcher, call, prepared

_SIZE = 1000
_MANY = [f"q{i}" for i in range(30)]


def _table(word: str, columns: list[str]) -> bytes:
    filled = ["yes"] * (_SIZE - 300) + [word] * 300
    return pd.DataFrame({c: filled for c in columns}).to_csv(index=False).encode()


def _word(ws, word: str) -> dict:
    return next(a for a in ws.get("anomalies") if a["id"] == f"token_as_missing:{word}")


def _reason(ws) -> str:
    return items.check_cleaning_recipe(ws).reason or ""


def test_a_word_on_many_columns_is_one_anomaly_that_code_settles(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("NA", _MANY))
    found = [a for a in ws.get("anomalies") if a["kind"] == "token_as_missing"]
    assert [a["id"] for a in found] == ["token_as_missing:NA"]
    assert found[0]["columns"] == _MANY and found[0]["open_columns"] == []
    assert found[0]["counts"] == {"n_cells": 300 * len(_MANY)}
    assert "token_as_missing" not in _reason(ws)
    assert ws.get("cleaning_recipe")["steps"] == []
    assert items.requirement_call(ws) is None


def test_a_word_that_may_be_an_answer_is_one_open_question(tmp_path):
    """Positive control of the test above: the same table with a word that can name an answer."""
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", _MANY))
    found = _word(ws, "None")
    assert found["open_columns"] == _MANY
    assert "token_as_missing:None" in _reason(ws)
    made = items.requirement_call(ws)
    assert made is not None and made[0] == "answer_word" and made[1].word == "None"


def test_every_finding_of_the_word_says_what_it_is_in_plain_words(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("NA", _MANY))
    (finding,) = [f for f in ws.get("findings") if f["id"] == "token_as_missing:NA"]
    assert "30 text columns" in finding["text"] and "no step is needed" in finding["text"]


def test_one_answer_closes_the_word_in_every_column_and_changes_no_cell(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b", "c"]))
    before = ws.get("cleaning_recipe")["hash"]
    with as_researcher():
        done = call(ctx, ws, "answer_word", word="None", answer="missing")
    assert done["ok"] and done["confirmed"] is True and done["columns"] == ["a", "b", "c"]
    assert _word(ws, "None")["open_columns"] == []
    assert "token_as_missing" not in _reason(ws)
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before


def test_the_researcher_keeps_a_word_as_an_answer_with_one_call(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b", "c"]))
    before = ws.get("cleaning_recipe")["hash"]
    with as_researcher():
        assert call(ctx, ws, "answer_word", word="None", answer="answer")["ok"]
    steps = ws.get("cleaning_recipe")["steps"]
    assert [(s["kind"], s["column"], s["cites"], s["codes"]) for s in steps] == [
        ("keep_word_as_level", c, "token_as_missing:None", ["None"]) for c in ("a", "b", "c")
    ]
    assert "token_as_missing" not in _reason(ws)
    assert ws.get("cleaning_recipe")["hash"] != before


def test_an_answer_for_some_columns_leaves_the_others_open(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]))
    with as_researcher():
        assert call(ctx, ws, "answer_word", word="None", answer="answer", columns=["a"])["ok"]
    assert "token_as_missing:None" in _reason(ws)
    assert words.open_words(ws)[0][1] == ["b"]
    with as_researcher():
        assert call(ctx, ws, "answer_word", word="None", answer="missing", columns=["b"])["ok"]
    assert "token_as_missing" not in _reason(ws)


def test_a_model_alone_cannot_keep_a_word_and_no_cell_changes(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]))
    before = ws.get("cleaning_recipe")["hash"]
    done = call(ctx, ws, "answer_word", word="None", answer="answer")
    assert done["confirmed"] is False
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before
    assert "nobody said" in _word(ws, "None")["text"].lower()


def test_a_recipe_step_of_a_model_cannot_keep_a_word_but_can_read_it_as_no_answer(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]))
    before = ws.get("cleaning_recipe")["hash"]
    step = {"column": "a", "cites": "token_as_missing:None", "codes": ["None"]}
    found = call(ctx, ws, "write_recipe_step", kind="keep_word_as_level", **step)
    assert "only the researcher" in found["error"]
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before
    # positive control: the step that changes no cell still goes through, and a researcher can keep
    assert call(ctx, ws, "write_recipe_step", kind="set_missing_codes", **step)["ok"]
    assert ws.get("cleaning_recipe")["hash"] == before
    other = {**step, "column": "b"}
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", kind="keep_word_as_level", **other)["ok"]
    assert ws.get("cleaning_recipe")["hash"] != before


def test_a_word_or_a_column_with_nothing_to_answer_is_refused(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]))
    with as_researcher():
        assert "no word" in call(ctx, ws, "answer_word", word="NULL", answer="missing")["error"]
        found = call(ctx, ws, "answer_word", word="None", answer="missing", columns=["zzz"])
    assert "zzz" in found["error"]
    assert _word(ws, "None")["open_columns"] == ["a", "b"]


def test_when_the_repair_ends_code_leaves_the_open_words_empty_and_the_recipe_can_finish(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", _MANY))
    assert "token_as_missing:None" in _reason(ws)
    assert words.leave_open_words(ws) is True
    assert "token_as_missing" not in _reason(ws)
    assert _word(ws, "None")["unconfirmed_columns"] == _MANY
    assert words.leave_open_words(ws) is False  # nothing is left, so the item is not checked again


def test_a_researcher_who_is_away_is_not_asked_and_the_recipe_can_finish(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]), away=True)
    assert _word(ws, "None")["open_columns"] == []
    assert _word(ws, "None")["unconfirmed_columns"] == ["a", "b"]
    assert "token_as_missing" not in _reason(ws)
    assert items.requirement_call(ws) is None
    assert ws.get("cleaning_recipe")["steps"] == []


def test_the_answer_is_the_researchers_at_every_preset():
    assert ACTIONS["dataset.answer_word"].floor is Level.must_ask


def test_a_question_about_a_word_no_one_waits_on_is_refused_before_the_researcher_is_asked(
    tmp_path,
):
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.cleaning import AnswerWordArgs, _precheck_answer_word

    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b", "c"]))
    with bound_workspace(ws):
        assert _precheck_answer_word(AnswerWordArgs(word="None")) is None  # open: ask
        assert "no word Nothing is waiting" in _precheck_answer_word(AnswerWordArgs(word="Nothing"))
        assert "not waiting for an answer in z" in _precheck_answer_word(
            AnswerWordArgs(word="None", columns=["z"])
        )
    with as_researcher():
        call(ctx, ws, "answer_word", word="None", answer="missing")
    with bound_workspace(ws):  # answered: asking again would be an empty question
        assert "no word None is waiting" in _precheck_answer_word(AnswerWordArgs(word="None"))
