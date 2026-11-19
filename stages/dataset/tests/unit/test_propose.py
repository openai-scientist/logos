"""propose: provenance is checked, content becomes concerns, and code orders the questions."""

import json

import pytest
from logos_contract.artifacts import DataCard
from logos_contract.case import ResearchCase
from logos_tables.profiling import profile

from logos_dataset import propose
from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from tests.fakes import Call, ScriptedLLM, case_params, host


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    return DataCard.model_validate(json.loads(built.model_dump_json()))


def ask(card, settings, llm, objective=None, **case):
    given = ResearchCase.from_params(case_params(objective, **case), settled=False)
    return propose.ask_questions(host(llm, settings), card, given, "")


def question(qid="Q1", **fields):
    base = {
        "id": qid,
        "text": "Does job satisfaction differ by remote work?",
        "variables": ["JobSat", "RemoteWork"],
        "rationale": "It shows whether remote work goes with satisfaction.",
    }
    return {**base, **fields}


def first_try_then(repair):
    """Q1 is valid on the first try and Q2 is not; ``repair`` answers the repair."""

    def reply(call: Call):
        bad = question("Q2", variables=["JobSat", "Salary"])
        return repair if call.repair else {"questions": [question("Q1"), bad]}

    return reply


@pytest.mark.parametrize(("n_missing", "shown"), [(50, True), (3, False)], ids=["large", "small"])
def test_a_small_row_count_of_a_column_is_not_sent_to_the_model(card, settings, n_missing, shown):
    for v in card.variables:
        v.summary.n_valid, v.summary.n_missing = 89713, n_missing
    llm = ScriptedLLM(propose=lambda c: {"questions": []})
    ask(card, settings, llm)
    assert ("89713" in llm.calls[0].user) is shown
