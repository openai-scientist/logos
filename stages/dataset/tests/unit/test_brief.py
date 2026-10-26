"""brief: the chosen question, and no brief when the run does not explore."""

import json

import pytest
from logos_contract.artifacts import DataCard, DatasetBrief
from logos_engine import StepError
from logos_tables.profiling import profile

from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from logos_dataset.steps import brief, describe, propose
from tests.fakes import case_params

QUESTION = {
    "id": "Q1",
    "text": "Does job satisfaction differ by remote work?",
    "variables": ["JobSat", "RemoteWork"],
    "n_complete": 100,
}


class Ctx:
    """The files of earlier steps, in memory."""

    def __init__(self, card, typed, objective=None, kind="explore_dataset"):
        self.params = case_params(objective, kind=kind, domains=("software engineering",))
        self.files = {
            (describe.STEP, describe.CARD): json.loads(card.model_dump_json()),
            (propose.STEP, propose.QUESTIONS): {"questions": [QUESTION]},
            (propose.STEP, propose.CHOICE): {"question_id": "Q1", "text": typed},
        }

    def read_json(self, step, name):
        return self.files[(step, name)]

    def exists(self, step, name):
        return (step, name) in self.files


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    return DataCard.model_validate(json.loads(built.model_dump_json()))


def run(card, typed, objective=None):
    result = brief.run(Ctx(card, typed, objective))
    doc = DatasetBrief.model_validate_json(result.outputs[brief.BRIEF])
    return doc, DataCard.model_validate_json(result.outputs[describe.CARD])


def test_the_chosen_question_is_recorded_as_proposed(card):
    doc, _ = run(card, "")
    assert doc.chosen.question_id == "Q1" and doc.chosen.source == "proposed"
    assert doc.chosen.text == QUESTION["text"] and doc.question.variables == [
        "JobSat",
        "RemoteWork",
    ]


def test_the_researcher_objective_does_not_replace_the_chosen_text(card):
    doc, _ = run(card, "", objective="Understand why satisfaction varies")
    assert doc.chosen.text == QUESTION["text"] and doc.chosen.source == "proposed"


def test_short_typed_text_is_ignored(card):
    doc, _ = run(card, "ok")
    assert doc.chosen.text == QUESTION["text"] and doc.chosen.source == "proposed"


def test_typed_text_of_enough_length_is_researcher_refined(card):
    doc, _ = run(card, "  Compare satisfaction across work modes  ")
    assert doc.chosen.text == "Compare satisfaction across work modes"
    assert doc.chosen.source == "researcher_refined"
    assert doc.chosen.question_id == "Q1"


def test_long_typed_text_is_cut_on_a_word_boundary_with_a_gap(card):
    typed = "alpha " * 500  # 3000 characters
    doc, out = run(card, typed)
    assert len(doc.chosen.text) <= brief.MAX_OBJECTIVE
    assert doc.chosen.text.endswith("alpha") and not doc.chosen.text.endswith(" ")
    assert any("typed at the gate" in g and "2999" in g for g in out.gaps)


def test_cut_does_not_split_a_word():
    cut, gap = brief.clean_typed("word " * 399 + "x" * 30)  # the cut falls inside the last word
    assert cut == ("word " * 399).strip() and gap


def test_text_at_the_limit_is_kept_whole():
    text = "a" * brief.MAX_OBJECTIVE
    assert brief.clean_typed(text) == (text, None)
    assert brief.clean_typed("a" * (brief.MIN_OBJECTIVE - 1)) == ("", None)


def test_the_case_domains_are_kept(card):
    doc, _ = run(card, "")
    assert doc.domains == ["software engineering"]


def test_the_markdown_lists_questions_with_variables_and_no_role_lines(card):
    result = brief.run(Ctx(card, ""))
    text = result.outputs[brief.BRIEF_MD]
    assert "## Chosen question Q1" in text and "- JobSat" in text and "- RemoteWork" in text
    assert "Outcome" not in text and "Predictors" not in text and "Objective" not in text


@pytest.mark.parametrize("kind", ["test", "compare", "explain"])
def test_a_run_that_is_not_exploring_republishes_the_card_and_writes_no_brief(card, kind):
    ctx = Ctx(card, "", objective="Does salary change satisfaction?", kind=kind)
    del ctx.files[(propose.STEP, propose.QUESTIONS)]
    del ctx.files[(propose.STEP, propose.CHOICE)]
    result = brief.run(ctx)
    assert set(result.outputs) == {describe.CARD, describe.CARD_MD}
    DataCard.model_validate_json(result.outputs[describe.CARD])


def test_a_missing_case_fails_the_brief(card):
    ctx = Ctx(card, "")
    ctx.params = {}
    with pytest.raises(StepError) as raised:
        brief.run(ctx)
    assert raised.value.code == "VALIDATION_ERROR"
