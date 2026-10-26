"""describe and propose against recorded provider replies.

The replies were written by hand in the shape a real provider returns. ``ReplayLLM`` compares the
tools sent now with the recorded request, so a changed tool schema fails here."""

import json
from pathlib import Path

import pytest
from logos_contract.artifacts import DataCard
from logos_contract.case import ResearchCase
from logos_engine.testing.replay import ReplayLLM
from logos_tables.profiling import profile

from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from logos_dataset.steps import describe, propose
from tests.fakes import case_params, host

HERE = Path(__file__).parent


@pytest.fixture
def data(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    card = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    return json.loads(card.model_dump_json())


def test_describe_runs_on_a_recorded_reply(data):
    log = describe._Log()
    llm = ReplayLLM.from_dir(HERE / "describe")
    describe._describe_batch(host(llm), llm, data, ["RemoteWork"], "", log)
    assert log.errors == [] and log.gaps == []
    v = next(v for v in data["variables"] if v["name"] == "RemoteWork")
    assert v["description"] == "Where the respondent mostly works"


def test_propose_runs_on_a_recorded_reply(data, settings):
    card = DataCard.model_validate(data)
    ctx = host(ReplayLLM.from_dir(HERE / "propose"), settings)
    accepted, log = propose.ask_questions(
        ctx, card, ResearchCase.from_params(case_params(), settled=False), ""
    )
    assert log["errors"] == [] and [q["id"] for q in accepted] == ["Q1"]


def test_a_changed_tool_schema_fails_the_replay(data, monkeypatch):
    schema = dict(describe.VARIABLES_SCHEMA)
    schema["properties"] = {"renamed": schema["properties"]["variables"]}
    schema["required"] = ["renamed"]
    monkeypatch.setattr(describe, "VARIABLES_SCHEMA", schema)
    llm = ReplayLLM.from_dir(HERE / "describe")
    log = describe._Log()
    describe._describe_batch(host(llm), llm, data, ["RemoteWork"], "", log)
    assert any("properties changed" in e for e in log.errors)
