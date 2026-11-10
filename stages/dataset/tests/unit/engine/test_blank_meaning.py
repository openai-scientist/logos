"""The agent may state that an empty cell of a column has a meaning the documentation gives; code
accepts it only on a passage that is there, and the agent fills nothing."""

import pytest

from logos_dataset import documents
from logos_dataset.workspace import anomalies_of, put
from tests.support import call, prepared

TEXT = (
    "WorkExp: years of paid work, from 0 to 60. If you leave WorkExp blank, it means 0 (unpaid).\n"
    "JobSat: satisfaction. An empty JobSat means the person was not asked.\n"
    "Ghost: a column of an older file. If you leave Ghost blank, it means 0."
)
QUOTE = "If you leave WorkExp blank, it means 0"
OTHER = {
    "column": "JobSat",
    "meaning": "the person was not asked",
    "quote": "An empty JobSat means the person was not asked.",
}


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    records, _ = documents.stored([documents.Member("guide.txt", "document", TEXT.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)
    return ctx, ws


def _state(ctx, ws, **fields):
    args = {"column": "WorkExp", "meaning": "0", "quote": QUOTE, **fields}
    return call(ctx, ws, "state_blank_meaning", **args)


def _blank(ws):
    return [a for a in anomalies_of(ws) if a["kind"] == "blank_meaning"]


def test_a_quoted_meaning_of_an_empty_cell_becomes_a_finding_and_a_line_of_the_card(state):
    ctx, ws = state
    assert "error" not in _state(ctx, ws)
    (found,) = _blank(ws)
    assert found["columns"] == ["WorkExp"] and "means 0" in found["text"]
    assert "not filled" in found["text"] and "researcher decides" in found["text"]
    assert found["id"] == "blank_meaning:WorkExp" and found["source"] == "documentation"
    assert found["evidence"]["quote"] == QUOTE and found["evidence"]["locator"] == "guide.txt"
    assert any("WorkExp" in g and "means 0" in g for g in ws.get("data_card")["gaps"])
    assert ws.get("cleaning_recipe")["steps"] == []  # the agent fills nothing


def test_each_column_keeps_its_own_statement_and_stating_one_again_replaces_its_line(state):
    ctx, ws = state
    assert "error" not in _state(ctx, ws)
    assert "error" not in _state(ctx, ws, **OTHER)
    assert "error" not in _state(ctx, ws)  # the same statement again
    assert sorted(f["id"] for f in _blank(ws)) == ["blank_meaning:JobSat", "blank_meaning:WorkExp"]
    lines = [g for g in ws.get("data_card")["gaps"] if g.startswith("blank_meaning:")]
    assert sorted(g.split(":")[1] for g in lines) == ["JobSat", "WorkExp"]


@pytest.mark.parametrize(
    ("fields", "why"),
    [
        ({"quote": "If you skip WorkExp, it means 0 years"}, "not in the documentation"),
        ({"quote": "WorkExp: years of paid work, from 0 to 60."}, "does not say"),
        ({"meaning": "999"}, "does not state"),
        ({"column": "JobSat", "quote": QUOTE}, "does not name"),
        ({"quote": ""}, "needs"),
        ({"column": "Ghost", "quote": "If you leave Ghost blank, it means 0"}, "no column Ghost"),
    ],
    ids=[
        "absent quote",
        "no blank cue",
        "meaning not in quote",
        "other column",
        "no quote",
        "column not in the file",
    ],
)
def test_a_meaning_without_a_matching_quote_is_refused_and_nothing_is_stored(state, fields, why):
    ctx, ws = state
    refused = _state(ctx, ws, **fields)
    assert why in refused["error"] and _blank(ws) == []


def test_a_meaning_is_refused_when_no_documentation_was_read(tmp_path):
    ctx, ws = prepared(tmp_path)
    assert "no documentation" in _state(ctx, ws)["error"]
