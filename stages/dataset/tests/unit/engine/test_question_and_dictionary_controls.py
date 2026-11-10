"""Who a question column is, what a confirmation means and what a model's reading may not change."""

import pytest

from logos_dataset import handoff
from logos_dataset.tools import question
from logos_dataset.workspace import dictionary_of, put, row_of
from tests.support import (
    call,
    meanings,
    one_row,
    prepared,
    with_row,
)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    meanings(ws)
    return ctx, ws


def _spare(ws):
    taken = ("RemoteWork", "JobSat")
    return next(
        r["column"] for r in dictionary_of(ws) if r["role"] != "key" and r["column"] not in taken
    )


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


def _covariate(column):
    return {"label": "c", "kind": "covariate", "columns": [column], "coverage": "exact"}


def test_a_mapped_column_takes_the_role_of_its_requirement_over_an_earlier_one(state):
    ctx, ws = state
    with_row(ws, "RemoteWork", role="covariate")
    assert _map(ctx, ws)["ok"]
    assert row_of(ws, "RemoteWork")["role"] == "exposure"


def test_a_column_a_new_map_drops_loses_the_role_the_old_map_gave_it(state):
    ctx, ws = state
    spare = _spare(ws)
    _map(ctx, ws, _covariate(spare))
    assert row_of(ws, spare)["role"] == "covariate"
    _map(ctx, ws)
    assert row_of(ws, spare)["role"] == "other"


def test_a_mapped_exposure_cannot_be_given_a_lesser_role(state):
    ctx, ws = state
    _map(ctx, ws)
    result = one_row(ctx, ws, column="RemoteWork", role="covariate")
    assert "question map" in result["refused"][0]["error"]
    assert row_of(ws, "RemoteWork")["role"] == "exposure"


def test_an_outcome_outside_the_chosen_question_is_refused(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    put(
        ws,
        "questions",
        {"questions": [{"id": "Q1", "text": "a question text", "variables": ["RemoteWork"]}]},
    )
    reason = question.outcome_refusal(ws, {"column": "JobSat", "question_id": "Q1"})
    assert "not a variable of Q1" in reason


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
        return {"complete": counts}

    monkeypatch.setattr(question.tables, "ask_one", ask_one)
    monkeypatch.setattr(question, "with_lead_feedback", lambda notes, ctx: notes)
    return seen


def test_questions_cannot_be_renumbered_under_a_chosen_outcome(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [100])
    put(ws, "outcome", {"column": "JobSat", "question_id": "Q1", "concerns": []})
    assert "already chosen" in call(ctx, ws, "propose_questions")["error"]


def test_a_small_complete_count_is_not_shown_or_stored(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [3])
    result = call(ctx, ws, "propose_questions")
    assert result["questions"][0]["n_complete"] is None
    assert ws.get("questions")["questions"][0]["n_complete"] is None


def test_complete_counts_of_questions_read_the_cleaned_table(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    recipe = object()
    monkeypatch.setattr(question.derived, "recipe_of", lambda _ws: recipe)
    seen = _fake_questions(monkeypatch, [100])
    call(ctx, ws, "propose_questions")
    assert seen == [recipe]


def test_a_failed_leakage_screen_leaves_no_outcome(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    monkeypatch.setattr(question.tables, "ask_one", lambda *a, **k: {"error": "broken"})
    before = row_of(ws, "JobSat")
    assert "cannot be built" in call(ctx, ws, "define_outcome", column="JobSat")["error"]
    assert ws.get("outcome") is None and row_of(ws, "JobSat") == before


def test_the_dictionary_meaning_is_what_the_card_publishes(state):
    ctx, ws = state
    card = ws.get("data_card")
    variables = [
        {**v, "description": "monthly income"} if v["name"] == "JobSat" else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    with_row(ws, "JobSat", meaning="annual income")
    published = handoff.build_data_card(ws)
    assert (
        next(v for v in published["variables"] if v["name"] == "JobSat")["description"]
        == "annual income"
    )


ATTRIBUTES = {
    "measurement": "self_report",
    "design": "cross_section",
    "sampling": "unknown",
    "larger_set": "all developers worldwide",
    "represents": "unknown",
    "source": "model",
}


def _gap_map(ctx, ws):
    return _map(ctx, ws, {"label": "income", "kind": "covariate", "columns": [], "coverage": "gap"})


def _phrase(text):
    return " ".join(text.split())
