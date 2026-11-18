"""The map of the question drafted by a model before any agent task: code keeps a draft only when
`map_question` would take it, and the loop makes the next calls of the map itself."""

from __future__ import annotations

import pytest

from logos_dataset import items, mapping
from logos_dataset.workspace import put
from tests.support import meanings, prepared

QUESTION = "How does the work setting relate to job satisfaction?"
GOOD = {
    "requirements": [
        {"label": "exposure", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
        {"label": "outcome", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
    ]
}


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    return ctx, ws


def test_a_draft_that_map_question_would_take_has_no_problem(state):
    _, ws = state
    assert mapping.problems(ws, QUESTION, GOOD) == []


def test_a_column_the_table_lacks_a_missing_outcome_and_a_bad_shape_are_each_refused(state):
    _, ws = state
    invented = {"requirements": [{**GOOD["requirements"][0], "columns": ["NoSuchColumn"]}]}
    found = mapping.problems(ws, QUESTION, invented)
    assert any("NoSuchColumn" in p for p in found)
    assert any("outcome" in p for p in found)  # no outcome requirement either
    assert mapping.problems(ws, QUESTION, {"requirements": "none"})
    levels = {
        "requirements": [
            {**GOOD["requirements"][0], "levels": ["Imaginary"]},
            GOOD["requirements"][1],
        ]
    }
    assert mapping.problems(ws, QUESTION, levels)


def test_the_draft_is_due_once_the_columns_are_described_and_only_when_the_setting_is_on(
    tmp_path,
):
    ctx, ws = prepared(tmp_path)
    assert mapping.due(ctx, ws) is False  # no column has a meaning yet
    meanings(ws)
    assert mapping.due(ctx, ws) is True
    put(ws, items.MAP_DRAFT, {"requirements": None})
    assert mapping.due(ctx, ws) is False  # tried once
    put(ws, items.MAP_DRAFT, None)
    ctx.settings = ctx.settings.model_copy(update={"draft_map": False})
    assert mapping.due(ctx, ws) is False


def test_the_loop_maps_from_the_draft_then_asks_the_outcome_by_code(state):
    _, ws = state
    assert items.question_call(ws) is None  # no draft yet
    put(ws, items.MAP_DRAFT, {"requirements": None})
    assert items.question_call(ws) is None  # none could be written: the agent maps it
    put(ws, items.MAP_DRAFT, GOOD)
    name, args = items.question_call(ws)
    assert name == "map_question" and args.question == QUESTION
    assert [r.label for r in args.requirements] == ["exposure", "outcome"]


def test_the_draft_is_written_when_the_question_map_is_about_to_be_repaired(state, monkeypatch):
    ctx, ws = state
    drafted: list[int] = []
    monkeypatch.setattr(mapping, "draft", lambda c, w: drafted.append(1))
    mapping.before_item(ctx, ws, ["dictionary"])  # another item: no draft
    assert drafted == []
    mapping.before_item(ctx, ws, ["question_map"])  # whoever repairs it starts from the draft
    assert drafted == [1]
