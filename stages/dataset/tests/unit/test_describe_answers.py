"""describe: what is kept of a model's answer when part of it is missing or only a proposal."""

import json

import pytest
from logos_tables.profiling import profile

from logos_dataset import describe, propose
from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from tests.fakes import Call, ScriptedLLM, host

REMOTE = ["Flexible", "Hybrid", "In-person", "Remote"]


@pytest.fixture
def data(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    card = build_card(
        loaded,
        profile(loaded.frame, loaded, settings),
        settings,
        {"dataset": {"name": "SO"}},
        [],
        1,
    )
    return json.loads(card.model_dump_json())


def var(data, name):
    return next(v for v in data["variables"] if v["name"] == name)


def batch(llm, data, names):
    log = describe.Log()
    describe.describe_batch(host(llm), llm, data, names, "", log)
    return log


def item(**fields):
    return {"variables": [{"name": "RemoteWork", **fields}]}


def test_a_models_order_is_a_proposal_and_the_profiled_measure_stands(data):
    before = [x["value"] for x in var(data, "RemoteWork")["values"]]
    log = batch(
        ScriptedLLM(describe=lambda c: item(measure="ordinal", order=REMOTE)), data, ["RemoteWork"]
    )
    v = var(data, "RemoteWork")
    assert (v["measure"], v["measure_source"]) == ("nominal", "code")
    assert [x["value"] for x in v["values"]] == before
    assert any("RemoteWork" in gap and "ordered" in gap for gap in log.gaps)


def test_a_last_try_that_takes_the_order_back_leaves_no_proposal(data):
    def reply(call: Call):
        if call.repair:
            return item(measure="nominal")
        return {
            "variables": [
                {"name": "RemoteWork", "measure": "ordinal", "order": REMOTE},
                {"name": "JobSat", "role": "partition"},
            ]
        }

    log = batch(ScriptedLLM(describe=reply), data, ["RemoteWork", "JobSat"])
    assert var(data, "RemoteWork")["measure"] == "nominal"
    assert not any("ordered" in gap for gap in log.gaps)


def test_a_column_the_reply_leaves_out_is_asked_again_then_a_gap(data):
    llm = ScriptedLLM(describe=lambda c: {"variables": []})
    log = batch(llm, data, ["RemoteWork"])
    assert len(llm.calls) == 2 and "RemoteWork" not in log.answered
    assert any(gap.startswith("describe: RemoteWork") for gap in log.gaps)


def test_a_unit_that_was_refused_is_no_statement_of_no_unit(data):
    log = batch(
        ScriptedLLM(describe=lambda c: item(description="Where", unit="u" * 41)),
        data,
        ["RemoteWork"],
    )
    assert "RemoteWork" in log.refused_units


def test_a_dataset_answer_without_its_unit_is_a_gap(data):
    data.pop("unit_of_observation", None)
    llm = ScriptedLLM(dataset=lambda c: {"description": "what the table holds"})
    log = describe.Log()
    describe.dataset_fields(host(llm), llm, data, log)
    assert any("unit of observation" in gap for gap in log.gaps)


def test_an_identifier_shows_no_lowest_or_highest_value():
    v = {
        "name": "patient_no",
        "type": "numeric",
        "measure": "scale",
        "kind": "identifier",
        "role": "none",
        "flags": [],
        "values": [],
        "missing_values": [],
        "summary": {"n_valid": 9, "n_missing": 0, "n_distinct": 9, "min": 1001, "max": 1099},
    }
    assert set(describe.variable_view(v)["summary"]) == {"n_valid", "n_missing", "n_distinct"}


def test_a_short_name_that_is_a_common_word_is_not_replaced(so_csv, settings):
    from types import SimpleNamespace

    card = SimpleNamespace(
        variables=[
            SimpleNamespace(name="a", concept="annual income"),
            SimpleNamespace(name="score", concept="test score"),
        ]
    )
    assert propose.plain_text(card, "Is a higher score better?") == "Is a higher test score better?"


def test_a_question_on_an_identifier_or_personal_data_is_refused():
    from types import SimpleNamespace

    variables = {
        "id": SimpleNamespace(kind="identifier", flags=[]),
        "email": SimpleNamespace(kind="single", flags=["possible_pii"]),
        "score": SimpleNamespace(kind="single", flags=[]),
    }
    card = SimpleNamespace(variable=variables.get)
    question = {"id": "Q1", "text": "Does the score differ?", "variables": ["id", "email", "score"]}
    errors = propose.check_question(card, question, set())
    assert any("id" in e and "email" in e for e in errors)
    question["variables"] = ["score"]
    assert propose.check_question(card, question, set()) == []
