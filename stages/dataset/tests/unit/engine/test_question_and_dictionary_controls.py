"""Who a question column is, what a confirmation means and what a model's reading may not change."""

import pytest
from logos_engine.harness import bound_workspace

from logos_dataset.tools import dictionary as dictionary_tools
from logos_dataset.tools import question
from logos_dataset.workspace import put, row_of
from tests.support import (
    call,
    meanings,
    prepared,
    stated,
)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    meanings(ws)
    return ctx, ws


def _map(ctx, ws, *extra):
    return call(
        ctx,
        ws,
        "map_question",
        question="How does the work setting relate to job satisfaction?",
        requirements=[
            {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
            {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
            *extra,
        ],
    )


def _fake_questions(monkeypatch, counts):
    monkeypatch.setattr(
        question.propose,
        "ask_questions",
        lambda *a: (
            [{"id": "Q1", "text": "How does work relate?", "variables": ["RemoteWork", "JobSat"]}],
            {},
        ),
    )
    seen = []

    def ask_one(ctx, ws, source, op, recipe=None, **args):
        seen.append(recipe)
        return {"complete": counts, "rows": 1000}

    monkeypatch.setattr(question.tables, "ask_one", ask_one)
    monkeypatch.setattr(question, "with_lead_feedback", lambda notes, ctx: notes)
    return seen


def test_a_small_complete_count_is_not_shown_or_stored(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [3])
    result = call(ctx, ws, "propose_questions")
    assert result["questions"][0]["n_complete"] is None
    assert ws.get("questions")["questions"][0]["n_complete"] is None


def test_a_proposed_question_shows_no_small_count_in_its_concerns(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    card = ws.get("data_card")
    variables = [
        {
            **v,
            "summary": {**v["summary"], "n_valid": 3, "n_missing": 597},
            "flags": [*v["flags"], "high_missing"],
        }
        if v["name"] == "JobSat"
        else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    _fake_questions(monkeypatch, [100])
    concerns = call(ctx, ws, "propose_questions")["questions"][0]["concerns"]
    assert "JobSat is missing in most of its rows" in concerns
    assert not any("597" in c for c in concerns)


def test_a_failed_leakage_screen_leaves_no_outcome(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    monkeypatch.setattr(question.tables, "ask_one", lambda *a, **k: {"error": "broken"})
    before = row_of(ws, "JobSat")
    assert "cannot be built" in call(ctx, ws, "define_outcome", column="JobSat")["error"]
    assert ws.get("outcome") is None and row_of(ws, "JobSat") == before


ATTRIBUTES = {
    "measurement": "self_report",
    "design": "cross_section",
    "sampling": "unknown",
    "larger_set": "all developers worldwide",
    "represents": "unknown",
    "source": "model",
}


def test_a_statement_stays_the_agents_until_the_researcher_answers(state):
    ctx, ws = state
    quote = stated(ws, "a survey")
    call(ctx, ws, "set_source_attributes", **{**ATTRIBUTES, "source": "codebook", "quote": quote})
    stored = ws.get("source_attributes")
    assert set(stored["source_marks"].values()) == {"model"} and stored["evidence"]["quote"]
    held = next(
        t for t in dictionary_tools.dictionary_tools() if t.tool.name == "confirm_source_attributes"
    )
    with bound_workspace(ws):
        assert quote[:30] in held.describe(dictionary_tools.ConfirmAttributesArgs())


def _serve_leakage(monkeypatch, seen: list) -> None:
    """Every table question goes on as it is; the leakage screen is recorded and answers none."""
    real = question.tables.ask_one

    def served(ctx, ws, source_id, op, *args, **more):
        if op != "leakage":
            return real(ctx, ws, source_id, op, *args, **more)
        seen.append(more)
        return {"flags": []}

    monkeypatch.setattr(question.tables, "ask_one", served)


def test_the_leakage_flags_of_an_outcome_read_the_exploration_rows_only(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    seen: list = []
    _serve_leakage(monkeypatch, seen)
    answer = call(ctx, ws, "define_outcome", column="JobSat")
    [asked] = seen
    stored = ws.get("split")
    assert asked["rows"]["fractions"] == stored["fractions"] and stored["fractions"]["exploration"]
    assert asked["rows"]["parts"] == ["exploration"]
    assert answer["leakage_flags"] == [] and ws.get("leakage")["judged"] is True


def test_with_no_split_the_leakage_flags_are_not_judged_and_the_model_gets_none(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    put(ws, "split", None)
    seen: list = []
    _serve_leakage(monkeypatch, seen)
    answer = call(ctx, ws, "define_outcome", column="JobSat")
    assert not seen  # nothing was read
    assert answer["leakage_flags"] is None and "not judged" in answer["leakage_note"]
    assert ws.get("leakage")["judged"] is False
