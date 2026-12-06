"""describe: what a model may change, what is rejected, and what a researcher keeps."""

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
    variables = profile(loaded.frame, loaded, settings)
    card = build_card(
        loaded, variables, settings, {"dataset": {"name": "SO"}}, [], len(loaded.frame)
    )
    return json.loads(card.model_dump_json())


def var(data, name):
    return next(v for v in data["variables"] if v["name"] == name)


def batch(llm, data, names, notes=""):
    log = describe.Log()
    describe.describe_batch(host(llm), llm, data, names, notes, log)
    return log


def item(**fields):
    return {"variables": [{"name": "RemoteWork", **fields}]}


def test_a_model_never_overwrites_a_field_the_researcher_set(data):
    job = var(data, "JobSat")
    job.update(
        label="Job satisfaction",
        label_source="researcher",
        role="target",
        description="Self-rated, 1 to 10",
        researcher_fields=["label", "role", "description"],
    )
    remote = var(data, "RemoteWork")
    remote.update(
        measure="ordinal",
        measure_source="researcher",
        researcher_fields=["measure", "order"],
    )
    reply = {
        "variables": [
            {"name": "JobSat", "description": "model text", "role": "none", "concept": "sat"},
            {"name": "RemoteWork", "measure": "nominal"},
        ]
    }
    batch(ScriptedLLM(describe=lambda c: reply), data, ["JobSat", "RemoteWork"])
    assert (job["description"], job["role"], job["concept"]) == (
        "Self-rated, 1 to 10",
        "target",
        "sat",
    )
    assert var(data, "RemoteWork")["measure"] == "ordinal"


def test_the_model_reads_what_whole_numbers_are_and_a_scale_item_stays_ordinal(data):
    # code reads every column of a few whole numbers as an ordered scale, from the values alone
    item = var(data, "JobSat")
    assert (item["measure"], item["measure_source"]) == ("ordinal", "code")
    sessions = {**json.loads(json.dumps(item)), "name": "Sessions", "position": 99}
    data["variables"].append(sessions)
    # a 0 to 20 grade that code read as a count: a bounded score is a scale
    grade = {**sessions, "name": "G1", "position": 100, "measure": "count"}
    data["variables"].append(grade)
    reason = "the number of physiotherapy sessions attended: a count"
    reply = {
        "variables": [
            {"name": "JobSat", "measure": "ordinal", "description": "Self-rated, 1 to 10"},
            {"name": "Sessions", "measure": "count", "measure_reason": reason},
            {"name": "G1", "measure": "scale", "measure_reason": "a grade in points, 0 to 20"},
        ]
    }
    batch(ScriptedLLM(describe=lambda c: reply), data, ["JobSat", "Sessions", "G1"])
    found = {
        name: (var(data, name)["measure"], var(data, name)["measure_source"])
        for name in ("JobSat", "Sessions", "G1")
    }
    assert found == {
        "JobSat": ("ordinal", "code"),
        "Sessions": ("count", "llm"),
        "G1": ("scale", "llm"),
    }
    assert var(data, "Sessions")["measure_reason"] == reason


def test_the_model_view_has_no_data_row_and_marks_locked_fields(data):
    var(data, "JobSat")["researcher_fields"] = ["label"]
    view = describe.variable_view(var(data, "JobSat"))
    assert view["locked"] == ["label"] and "values" in view
    text = json.dumps([describe.variable_view(v) for v in data["variables"]])
    assert "user1@example.com" not in text and "free text 1 " not in text


# -- calls are logged and replayed -----------------------------------------------------------


def first_try_then(repair):
    """JobSat is valid on the first try and RemoteWork is not; ``repair`` answers the repair."""

    def reply(call: Call):
        if call.repair:
            return repair
        return {
            "variables": [
                {"name": "JobSat", "description": "How satisfied the respondent is"},
                {"name": "RemoteWork", "measure": "ordinal", "order": ["Remote"]},
            ]
        }

    return reply


@pytest.mark.parametrize(("n_missing", "shown"), [(50, True), (3, False)], ids=["large", "small"])
def test_a_small_row_count_of_a_column_is_not_sent_to_the_model(data, n_missing, shown):
    var(data, "JobSat")["summary"].update(n_valid=89713, n_missing=n_missing)
    llm = ScriptedLLM(describe=lambda c: {"variables": []})
    batch(llm, data, ["JobSat"])
    assert ("89713" in llm.calls[0].user) is shown
    assert var(data, "JobSat")["summary"]["n_missing"] == n_missing  # the card keeps its count
