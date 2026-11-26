"""A word read as missing is one decision, however many columns hold it: code settles the columns
where nothing makes it an answer, and the researcher is asked once about the rest."""

from __future__ import annotations

import pandas as pd

from logos_dataset import items
from tests.support import as_researcher, call, prepared

_SIZE = 1000


def _table(word: str, columns: list[str]) -> bytes:
    filled = ["yes"] * (_SIZE - 300) + [word] * 300
    return pd.DataFrame({c: filled for c in columns}).to_csv(index=False).encode()


def _word(ws, word: str) -> dict:
    return next(a for a in ws.get("anomalies") if a["id"] == f"token_as_missing:{word}")


def _reason(ws) -> str:
    return items.check_cleaning_recipe(ws).reason or ""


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


def test_a_model_alone_cannot_keep_a_word_and_no_cell_changes(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table("None", ["a", "b"]))
    before = ws.get("cleaning_recipe")["hash"]
    done = call(ctx, ws, "answer_word", word="None", answer="answer")
    assert done["confirmed"] is False
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before
    assert "nobody said" in _word(ws, "None")["text"].lower()
