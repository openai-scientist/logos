"""The agent notes what the documentation says of how the data came to be; code keeps a note only
on a passage that is in a document the run read, and the card shows it as a reading."""

from __future__ import annotations

import pytest

from logos_dataset import documents, method_notes
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.method_notes import _schema
from logos_dataset.workspace import put
from tests.support import call, meanings, prepared

TEXT = (
    "Recruitment: the survey link was posted on a developer site and anyone could answer it.\n"
    "Period: answers were collected between May and June 2025.\n"
    "JobSat: satisfaction with the job, on a scale from 1 to 10."
)
RECRUITED = {
    "topic": "recruitment",
    "statement": "People joined by answering a link posted on a developer site.",
    "quote": "the survey link was posted on a developer site and anyone could answer it",
}


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    records, _ = documents.stored([documents.Member("guide.txt", "document", TEXT.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)
    put(ws, "question_map", [{"column": "JobSat", "kind": "outcome"}])
    return ctx, ws


def quote(state, **args):
    ctx, ws = state
    return call(ctx, ws, "quote_method", **{**RECRUITED, **args})


def test_the_description_holds_every_rule_word_for_word_and_the_topics_are_an_enum(state):
    held = next(t for t in dataset_tools() if t.tool.name == "quote_method")
    for rule in method_notes.RULES:
        assert f"- {rule.text}" in held.tool.description
    assert _schema(state[1])["properties"]["topic"]["enum"] == [
        "recruitment",
        "period",
        "scale:JobSat",
    ]


def test_a_note_on_a_passage_that_is_there_is_kept_with_a_locator_and_shown_as_a_reading(state):
    _, ws = state
    assert method_notes.check_method_notes(ws).ok is False
    assert quote(state)["check"] == "accepted"
    note = method_notes.notes(ws)["recruitment"]
    assert note["evidence"]["locator"] == "guide.txt" and not note["silent"]
    (line,) = method_notes.lines(method_notes.notes(ws))
    assert "How the people were recruited" in line and "not confirmed" in line
    assert "guide.txt" in line


def test_each_way_to_break_a_note_comes_back_with_the_rule_and_the_fix(state):
    broken = {
        "a topic that is not offered": {"topic": "weather"},
        "a passage that is not in the documents": {"quote": "people were invited by post"},
        "a number the passage lacks": {"statement": "About 5000 people joined by link."},
        "a silent topic with a sentence": {"silent": True},
        "no passage": {"quote": ""},
        "no period": {"statement": RECRUITED["statement"].rstrip(".")},
        "a scale whose passage does not name the column": {
            "topic": "scale:JobSat",
            "statement": "Answers were collected in May.",
            "quote": "answers were collected between May and June 2025",
        },
    }
    for label, args in broken.items():
        result = quote(state, **args)
        assert "error" in result and result["check"] and result["next"], label
    assert method_notes.notes(state[1]) == {}


def test_a_scale_needs_a_passage_that_names_its_column(state):
    result = quote(
        state,
        topic="scale:JobSat",
        statement="JobSat is satisfaction on a scale from 1 to 10.",
        quote="JobSat: satisfaction with the job, on a scale from 1 to 10.",
    )
    assert result["check"] == "accepted"


def test_every_topic_marked_silent_or_noted_meets_the_goal_and_none_without_documents(state):
    _, ws = state
    quote(state)
    quote(state, topic="period", statement="", quote="", silent=True)
    quote(state, topic="scale:JobSat", statement="", quote="", silent=True)
    assert method_notes.check_method_notes(ws).ok is True
    put(ws, documents.DOCUMENTS, [])
    put(ws, method_notes.NOTES, {})
    check = method_notes.check_method_notes(ws)
    assert check.ok and check.not_applicable


def test_the_card_carries_the_notes_under_their_own_heading(tmp_path):
    from logos_dataset import handoff
    from tests.support import mapped

    ctx, ws = prepared(tmp_path)
    records, _ = documents.stored([documents.Member("guide.txt", "document", TEXT.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)
    mapped(ctx, ws)
    assert "What the documentation says" not in handoff.build_data_card_markdown(ws)
    call(ctx, ws, "quote_method", **RECRUITED)
    markdown = handoff.build_data_card_markdown(ws)
    assert "What the documentation says of the method" in markdown
    assert "How the people were recruited" in markdown and "not confirmed" in markdown
