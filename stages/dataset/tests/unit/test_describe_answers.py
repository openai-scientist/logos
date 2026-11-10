"""describe: what is kept of a model's answer when part of it is missing or only a proposal."""

import json

import pytest
from logos_tables.profiling import profile

from logos_dataset import describe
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
