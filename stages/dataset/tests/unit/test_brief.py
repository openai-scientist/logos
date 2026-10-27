"""brief: the Markdown of the research brief."""

import json

import pytest
from logos_contract.artifacts import Chosen, DataCard, DatasetBrief, Question
from logos_tables.profiling import profile

from logos_dataset import brief
from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset

QUESTION = {
    "id": "Q1",
    "text": "Does job satisfaction differ by remote work?",
    "variables": ["JobSat", "RemoteWork"],
    "n_complete": 100,
}


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    return DataCard.model_validate(json.loads(built.model_dump_json()))


def test_the_markdown_lists_questions_with_variables_and_no_role_lines(card):
    doc = DatasetBrief(
        data_card_sha256="0" * 64,
        questions=[Question.model_validate(QUESTION)],
        chosen=Chosen(question_id="Q1", text=QUESTION["text"], source="proposed"),
        domains=["software engineering"],
    )
    text = brief.render_brief(doc, card)
    assert "## Chosen question Q1" in text and "- JobSat" in text and "- RemoteWork" in text
    assert "Outcome" not in text and "Predictors" not in text and "Objective" not in text
