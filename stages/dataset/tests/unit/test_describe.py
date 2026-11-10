"""describe: what a model may change, what is rejected, and what a researcher keeps."""

import copy
import json

import pytest
from logos_engine import DirectoryLogStore, ProviderUnavailable
from logos_tables.profiling import profile

from logos_dataset import describe
from logos_dataset.card import build_card
from logos_dataset.prompts import load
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


def test_valid_reply_is_applied_with_source_llm(data):
    llm = ScriptedLLM(
        describe=lambda c: item(
            description="Where the respondent works",
            concept="work location",
            label="Remote work",
            measure="ordinal",
            order=["Remote", "Hybrid", "Flexible", "In-person"],
            role="target",
        )
    )
    log = batch(llm, data, ["RemoteWork"])
    v = var(data, "RemoteWork")
    assert (v["label"], v["label_source"]) == ("Remote work", "llm")
    assert (v["measure"], v["measure_source"]) == ("nominal", "code")  # an order is a proposal
    assert (v["description"], v["concept"], v["role"]) == (
        "Where the respondent works",
        "work location",
        "target",
    )
    assert [g for g in log.gaps if "Remote, Hybrid, Flexible, In-person" in g] == log.gaps
    assert len(log.gaps) == 1 and len(llm.calls) == 1


def test_order_that_is_not_a_permutation_is_repaired_then_dropped_with_a_gap(data):
    llm = ScriptedLLM(describe=lambda c: item(measure="ordinal", order=["Remote", "Hybrid"]))
    log = batch(llm, data, ["RemoteWork"])
    v = var(data, "RemoteWork")
    assert v["measure"] == "nominal" and v["measure_source"] == "code"
    assert [c.repair for c in llm.calls] == [False, True]
    assert "order lacks" in llm.calls[1].messages[-1]["content"]
    assert len(log.gaps) == 1 and log.gaps[0].startswith("describe: RemoteWork: order lacks")


def test_a_repair_that_fixes_the_item_leaves_no_gap(data):
    def reply(call: Call):
        order = REMOTE if call.repair else ["Remote"]
        return item(measure="ordinal", order=order)

    log = batch(ScriptedLLM(describe=reply), data, ["RemoteWork"])
    assert var(data, "RemoteWork")["measure"] == "nominal"
    assert len(log.gaps) == 1 and "read the values as ordered" in log.gaps[0]


@pytest.mark.parametrize(
    "bad",
    [
        {"measure": "scale"},  # only nominal text to ordinal may change
        {"measure": "ordinal"},  # ordinal needs its order
        {"description": "x" * 301},
        {"concept": "y" * 61},
        {"role": "partition"},
    ],
)
def test_items_that_break_the_rules_are_dropped(data, bad):
    log = batch(ScriptedLLM(describe=lambda c: item(**bad)), data, ["RemoteWork"])
    v = var(data, "RemoteWork")
    assert (v["measure"], v["role"], v.get("description")) == ("nominal", "input", None)
    assert len(log.gaps) == 1


def test_numeric_ordinal_cannot_be_reordered_by_the_model(data):
    before = [x["value"] for x in var(data, "JobSat")["values"]]
    reply = {"variables": [{"name": "JobSat", "measure": "ordinal", "order": ["10", "1"]}]}
    log = batch(ScriptedLLM(describe=lambda c: reply), data, ["JobSat"])
    assert [x["value"] for x in var(data, "JobSat")["values"]] == before and log.gaps == []


def test_an_order_without_a_change_of_measure_is_ignored(data):
    """Live models send every declared key: an order with an unchanged measure is no error."""
    reply = item(description="Where the respondent works", measure="nominal", order=["x"])
    llm = ScriptedLLM(describe=lambda c: reply)
    log = batch(llm, data, ["RemoteWork"])
    v = var(data, "RemoteWork")
    assert (v["measure"], v["description"]) == ("nominal", "Where the respondent works")
    assert log.gaps == [] and len(llm.calls) == 1


def test_an_invalid_field_drops_only_that_field(data):
    reply = item(description="Where the respondent works", role="target", measure="scale")
    log = batch(ScriptedLLM(describe=lambda c: reply), data, ["RemoteWork"])
    v = var(data, "RemoteWork")
    assert (v["description"], v["role"], v["measure"]) == (
        "Where the respondent works",
        "target",
        "nominal",
    )
    assert len(log.gaps) == 1 and "measure can change only" in log.gaps[0]


def test_a_count_variable_sent_back_as_count_is_no_error_and_keeps_its_other_fields(data):
    var(data, "JobSat")["measure"] = "count"
    reply = {"variables": [{"name": "JobSat", "description": "How satisfied", "measure": "count"}]}
    llm = ScriptedLLM(describe=lambda c: reply)
    log = batch(llm, data, ["JobSat"])
    v = var(data, "JobSat")
    assert (v["measure"], v["description"]) == ("count", "How satisfied")
    assert log.gaps == [] and len(llm.calls) == 1


@pytest.mark.parametrize(
    "name, held, sent",
    [
        ("RemoteWork", "nominal", "count"),
        ("JobSat", "count", "scale"),  # positive control: the rule that held before, still holds
        ("JobSat", "count", "ordinal"),
    ],
    ids=["to count", "from count to scale", "from count to ordinal"],
)
def test_a_model_cannot_change_a_measure_to_or_from_count(data, name, held, sent):
    var(data, name)["measure"] = held
    reply = {"variables": [{"name": name, "measure": sent, "order": ["1"]}]}
    log = batch(ScriptedLLM(describe=lambda c: reply), data, [name])
    assert var(data, name)["measure"] == held
    assert len(log.gaps) == 1 and "measure can change only" in log.gaps[0]


def test_the_submit_schema_and_the_prompt_declare_count():
    items = describe.VARIABLES_SCHEMA["properties"]["variables"]["items"]
    assert items["properties"]["measure"]["enum"] == ["nominal", "ordinal", "scale", "count"]
    assert "whose measure is count keeps it" in load("describe")["system"]


def test_a_label_is_set_only_when_the_card_has_none(data):
    var(data, "JobSat").update(label="Satisfaction", label_source="file")
    reply = {
        "variables": [{"name": "JobSat", "label": "Other"}, {"name": "Comment", "label": "Free"}]
    }
    batch(ScriptedLLM(describe=lambda c: reply), data, ["JobSat", "Comment"])
    assert var(data, "JobSat")["label"] == "Satisfaction"
    assert (var(data, "Comment")["label"], var(data, "Comment")["label_source"]) == ("Free", "llm")


def test_a_failed_batch_is_a_gap_and_the_next_batch_runs(data):
    def reply(call: Call):
        if "JobSat" in call.names:
            return RuntimeError("provider down")
        return {"variables": [{"name": n, "description": "d"} for n in call.names]}

    llm = ScriptedLLM(describe=reply)
    log = describe.Log()
    first, second = ["ResponseId", "JobSat"], ["YearsCode", "RemoteWork"]
    describe.describe_batch(host(llm), llm, data, first, "", log)
    describe.describe_batch(host(llm), llm, data, second, "", log)
    assert log.gaps == ["describe: variables ResponseId..JobSat not described"]
    assert var(data, "RemoteWork")["description"] == "d"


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


def test_the_model_view_has_no_data_row_and_marks_locked_fields(data):
    var(data, "JobSat")["researcher_fields"] = ["label"]
    view = describe.variable_view(var(data, "JobSat"))
    assert view["locked"] == ["label"] and "values" in view
    text = json.dumps([describe.variable_view(v) for v in data["variables"]])
    assert "user1@example.com" not in text and "free text 1 " not in text


def test_a_reply_that_is_not_json_is_rejected_twice_and_a_gap(data):
    llm = ScriptedLLM(describe=lambda c: "not json")
    log = batch(llm, data, ["RemoteWork"])
    assert [c.repair for c in llm.calls] == [False, True]
    assert len(log.errors) == 1 and log.gaps and log.gaps[0].startswith("describe: RemoteWork: ")


@pytest.mark.parametrize("name", ["VARIABLES_SCHEMA", "DATASET_SCHEMA"])
def test_every_submit_tool_declares_its_keys(data, name):
    # Live 2026-10-20: a submit tool of bare {"type": "object"} made the provider send {}.
    seen = []

    class Client(ScriptedLLM):
        def complete(self, messages, tools, **kwargs):
            seen.append(tools[0]["function"])
            return super().complete(messages, tools, **kwargs)

    llm = Client()
    if name == "VARIABLES_SCHEMA":
        batch(llm, data, ["RemoteWork"])
    else:
        describe.dataset_fields(host(llm), llm, data, describe.Log())
    function = seen[0]
    assert function["name"] == "submit" and function["parameters"] == getattr(describe, name)
    assert function["parameters"]["properties"] and function["parameters"]["required"]


def test_the_merged_rare_levels_entry_is_not_a_level_to_order():
    from logos_tables.profiling import merged_value

    v = {
        "name": "Age",
        "values": [{"value": "18-24"}, {"value": "25-34"}, {"value": merged_value(3)}],
    }
    assert describe.listed(v) == ["18-24", "25-34"]
    assert describe.check_order(v, ["18-24", "25-34"]) == []


def test_provider_unavailable_in_describe_propagates(data):
    llm = ScriptedLLM(describe=lambda c: ProviderUnavailable("503"))
    with pytest.raises(ProviderUnavailable):
        batch(llm, data, ["RemoteWork"])


def test_call_failed_in_describe_stays_a_gap(data):
    llm = ScriptedLLM(describe=lambda c: RuntimeError("boom"))
    log = batch(llm, data, ["RemoteWork"])
    assert any("not described" in g for g in log.gaps)


# -- calls are logged and replayed -----------------------------------------------------------


def test_the_last_try_keeps_the_valid_part_and_records_the_rest_as_gaps_and_a_rerun_replays_it(
    data, tmp_path
):
    reply = {
        "variables": [
            {"name": "JobSat", "description": "Self-rated satisfaction"},
            {"name": "RemoteWork", "description": "Where the respondent works", "measure": "scale"},
        ]
    }
    llm, logs = ScriptedLLM(describe=lambda c: reply), DirectoryLogStore(tmp_path)
    names, fresh = ["JobSat", "RemoteWork"], copy.deepcopy(data)
    log = describe.Log()
    describe.describe_batch(host(llm, logs=logs), llm, data, names, "", log)
    assert [c.repair for c in llm.calls] == [False, True]
    sent = llm.calls[1].messages[-1]["content"]
    assert "Some items are not valid" in sent and "complete corrected answer" in sent
    assert "RemoteWork: measure can change only" in sent
    assert var(data, "JobSat")["description"] == "Self-rated satisfaction"
    remote = var(data, "RemoteWork")
    assert (remote["description"], remote["measure"]) == ("Where the respondent works", "nominal")
    assert len(log.gaps) == 1 and log.gaps[0].startswith("describe: RemoteWork: measure can change")
    assert list(log.repairs[0]["errors"]) == ["RemoteWork"]
    replayed = describe.Log()
    describe.describe_batch(host(llm, logs=logs), llm, fresh, names, "", replayed)
    assert len(llm.calls) == 2  # the replay made no model call
    assert (replayed.gaps, replayed.repairs) == (log.gaps, log.repairs)
    assert var(fresh, "JobSat")["description"] == "Self-rated satisfaction"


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


def test_a_variable_valid_on_the_first_try_and_left_out_of_the_repair_keeps_its_fields(data):
    fixed = {"variables": [{"name": "RemoteWork", "measure": "ordinal", "order": REMOTE}]}
    log = batch(ScriptedLLM(describe=first_try_then(fixed)), data, ["JobSat", "RemoteWork"])
    assert var(data, "JobSat")["description"] == "How satisfied the respondent is"
    assert len(log.gaps) == 1 and "read the values as ordered" in log.gaps[0]
    errors = log.repairs[0]["errors"]["RemoteWork"]
    assert len(errors) >= 1 and all("; " not in e for e in errors)  # one entry per error


def test_a_provider_error_on_the_repair_keeps_the_first_tries_valid_fields(data):
    llm = ScriptedLLM(describe=first_try_then(RuntimeError("boom")))
    log = batch(llm, data, ["JobSat", "RemoteWork"])
    assert var(data, "JobSat")["description"] == "How satisfied the respondent is"
    assert var(data, "RemoteWork")["measure"] == "nominal"
    assert [g.split(":")[1].strip() for g in log.gaps] == ["RemoteWork"] and log.errors


def test_a_unit_is_collected_and_one_over_the_limit_is_dropped(data):
    llm = ScriptedLLM(describe=lambda c: item(unit="years", description="d"))
    assert batch(llm, data, ["RemoteWork"]).units == {"RemoteWork": "years"}
    too_long = ScriptedLLM(describe=lambda c: item(unit="y" * 41, description="d"))
    log = batch(too_long, data, ["RemoteWork"])
    assert log.units == {} and any("unit" in gap for gap in log.gaps)


@pytest.mark.parametrize(("n_missing", "shown"), [(50, True), (3, False)], ids=["large", "small"])
def test_a_small_row_count_of_a_column_is_not_sent_to_the_model(data, n_missing, shown):
    var(data, "JobSat")["summary"].update(n_valid=89713, n_missing=n_missing)
    llm = ScriptedLLM(describe=lambda c: {"variables": []})
    batch(llm, data, ["JobSat"])
    assert ("89713" in llm.calls[0].user) is shown
    assert var(data, "JobSat")["summary"]["n_missing"] == n_missing  # the card keeps its count
