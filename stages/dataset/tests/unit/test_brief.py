"""brief: the objective text typed at the gate."""

import json

import pytest
from logos_contract.artifacts import DataCard, DatasetBrief
from logos_engine import StepError

from logos_dataset.card import build_card
from logos_dataset.profiling import profile
from logos_dataset.reading import read_dataset
from logos_dataset.steps import brief, describe, propose
from tests.fakes import case_params

QUESTION = {
    "id": "Q1",
    "text": "Does job satisfaction differ by remote work?",
    "family": "difference",
    "outcome": ["JobSat"],
    "predictors": ["RemoteWork"],
    "covariates": [],
    "n_complete": 100,
}


class Ctx:
    """The files of earlier steps, in memory."""

    def __init__(self, card, typed, objective=None):
        self.params = case_params(objective, domains=("software engineering",))
        self.files = {
            (describe.STEP, describe.CARD): json.loads(card.model_dump_json()),
            (propose.STEP, propose.QUESTIONS): {"questions": [QUESTION], "unmeasured": []},
            (propose.STEP, propose.CHOICE): {"question_id": "Q1", "text": typed},
        }

    def read_json(self, step, name):
        return self.files[(step, name)]

    def exists(self, step, name):
        return (step, name) in self.files


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(loaded, profile(loaded.frame, loaded, settings), settings, {}, [])
    return DataCard.model_validate(json.loads(built.model_dump_json()))


def run(card, typed, objective=None):
    result = brief.run(Ctx(card, typed, objective))
    doc = DatasetBrief.model_validate_json(result.outputs[brief.BRIEF])
    return doc, DataCard.model_validate_json(result.outputs[describe.CARD])


def test_short_typed_text_is_ignored_and_the_researcher_objective_stays(card):
    doc, _ = run(card, "ok", objective="Understand why satisfaction varies")
    assert doc.objective.text == "Understand why satisfaction varies"
    assert doc.objective.source == "researcher"


def test_short_typed_text_without_an_objective_gives_the_question_text(card):
    doc, _ = run(card, "short", objective=None)
    assert doc.objective.text == QUESTION["text"] and doc.objective.source == "proposed"


def test_typed_text_of_enough_length_refines_the_objective(card):
    doc, _ = run(
        card, "  Compare satisfaction across work modes  ", objective="Something else long"
    )
    assert doc.objective.text == "Compare satisfaction across work modes"
    assert doc.objective.source == "researcher_refined"


def test_long_typed_text_is_cut_on_a_word_boundary_with_a_gap(card):
    typed = "alpha " * 500  # 3000 characters
    doc, out = run(card, typed)
    assert len(doc.objective.text) <= brief.MAX_OBJECTIVE
    assert doc.objective.text.endswith("alpha") and not doc.objective.text.endswith(" ")
    assert any("objective typed at the gate" in g and "2999" in g for g in out.gaps)


def test_cut_does_not_split_a_word():
    cut, gap = brief.clean_typed("word " * 399 + "x" * 30)  # the cut falls inside the last word
    assert cut == ("word " * 399).strip() and gap


def test_text_at_the_limit_is_kept_whole():
    text = "a" * brief.MAX_OBJECTIVE
    assert brief.clean_typed(text) == (text, None)
    assert brief.clean_typed("a" * (brief.MIN_OBJECTIVE - 1)) == ("", None)


def test_a_researcher_problem_becomes_the_objective_and_the_case_domains_are_kept(card):
    doc, _ = run(card, "", objective="Understand why satisfaction varies")
    assert doc.objective.source == "researcher"
    assert doc.objective.text == "Understand why satisfaction varies"
    assert doc.domains == ["software engineering"]


def test_a_missing_case_fails_the_brief(card):
    ctx = Ctx(card, "")
    ctx.params = {}
    with pytest.raises(StepError) as raised:
        brief.run(ctx)
    assert raised.value.code == "VALIDATION_ERROR"
