"""describe: what a model may change, what is rejected, and what a researcher keeps."""

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from logos_contract.artifacts import DataCard, DataSource
from logos_engine import Answer, DirectoryLogStore, ProviderUnavailable
from logos_tables.profiling import profile

from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from logos_dataset.steps import describe
from tests.fakes import Call, Host, ScriptedLLM, host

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
    assert (v["measure"], v["measure_source"]) == ("ordinal", "llm")
    assert (v["description"], v["concept"], v["role"]) == (
        "Where the respondent works",
        "work location",
        "target",
    )
    listed = [x["value"] for x in v["values"]]
    assert (
        listed[:4] == ["Remote", "Hybrid", "Flexible", "In-person"] and v["values"][-1]["missing"]
    )
    assert log.gaps == [] and len(llm.calls) == 1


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
    assert var(data, "RemoteWork")["measure"] == "ordinal" and log.gaps == []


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


def test_researcher_edits_are_applied_with_source_researcher_and_never_overwritten(data):
    log = describe.Log()
    edits = [
        {"name": "JobSat", "field": "label", "value": "Job satisfaction"},
        {"name": "JobSat", "field": "role", "value": "target"},
        {"name": "JobSat", "field": "description", "value": "Self-rated, 1 to 10"},
        {"name": "RemoteWork", "field": "measure", "value": "ordinal"},
        {"name": "RemoteWork", "field": "order", "value": REMOTE},
    ]
    describe._apply_edits(data, edits, log)
    job = var(data, "JobSat")
    assert (job["label"], job["label_source"], job["role"]) == (
        "Job satisfaction",
        "researcher",
        "target",
    )
    assert var(data, "RemoteWork")["measure_source"] == "researcher" and log.gaps == []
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


def test_an_invalid_edit_becomes_a_gap_not_an_error(data):
    log = describe.Log()
    describe._apply_edits(
        data,
        [
            {"name": "Nope", "field": "label", "value": "x"},
            {"name": "RemoteWork", "field": "order", "value": ["Remote"]},
            {"name": "RemoteWork", "field": "measure", "value": "scale"},
            {"name": "RemoteWork", "field": "colour", "value": "red"},
        ],
        log,
    )
    assert len(log.gaps) == 4 and all(g.startswith("describe: ") for g in log.gaps)
    assert var(data, "RemoteWork")["measure"] == "nominal"


def test_marking_a_listed_value_missing_recomputes_the_counts(data):
    before = dict(var(data, "RemoteWork")["summary"])
    log = describe.Log()
    describe._apply_edits(
        data, [{"name": "RemoteWork", "field": "missing_values", "value": ["NA", "Flexible"]}], log
    )
    v = var(data, "RemoteWork")
    flexible = next(x for x in v["values"] if x["value"] == "Flexible")
    assert flexible["missing"] and v["values"][-1]["missing"]
    assert v["summary"]["n_valid"] == before["n_valid"] - flexible["count"]
    assert v["summary"]["n_missing"] == before["n_missing"] + flexible["count"]
    assert v["missing_source"] == "researcher" and len(log.gaps) == 1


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


# -- open questions ------------------------------------------------------------------------


class FakeCtx:
    """What ``describe`` needs of a run context to ask: ``ask`` returns the scripted answer."""

    def __init__(self, option_id="a", by="researcher", text=""):
        self.option_id, self.by, self.text = option_id, by, text
        self.asked = []

    def ask(self, question, options, recommended, why):
        self.asked.append((question, [o.id for o in options], recommended, why))
        labels = {o.id: o.label for o in options} | {"other": "None of these: type the answer"}
        label = labels[self.option_id]
        return Answer(option_id=self.option_id, label=label, text=self.text, by=self.by)


def with_work_exp(data):
    """A variable whose label says a zero answer is left blank."""
    v = copy.deepcopy(var(data, "JobSat"))
    v.update(
        name="WorkExp", position=len(data["variables"]), label="Years worked (if 0, leave blank)"
    )
    data["variables"].append(v)
    data["n_columns"] += 1


def question(variables, **changes):
    item = {
        "variables": variables,
        "question": "Is a blank WorkExp zero?",
        "options": [
            {"id": "zero", "label": "Zero", "effect": "blank_is_zero"},
            {"id": "keep", "label": "Missing", "effect": "keep"},
        ],
        "recommended": "keep",
        "why": "the label says: if 0, leave blank",
    }
    return {"variables": [], "open_questions": [{**item, **changes}]}


def asked(llm, data, names, ctx):
    log = batch(llm, data, names)
    describe._ask_open_questions(ctx, data, log)
    return log


def test_blank_is_zero_answer_sets_blank_means_and_a_decision(data):
    with_work_exp(data)
    ctx = FakeCtx("zero")
    asked(ScriptedLLM(describe=lambda c: question(["WorkExp"])), data, ["WorkExp"], ctx)
    card = DataCard.model_validate(data)
    assert card.variable("WorkExp").blank_means == "0"
    assert (card.decisions[0].by, card.decisions[0].option) == ("researcher", "zero")
    assert ctx.asked[0][1:3] == (["zero", "keep"], "keep")


def test_missing_answer_adds_the_levels_to_missing_values(data):
    reply = question(
        ["RemoteWork"],
        question="Is Hybrid a real answer?",
        options=[
            {"id": "m", "label": "Treat Hybrid as missing", "effect": "missing"},
            {"id": "k", "label": "Keep it", "effect": "keep"},
        ],
        recommended="k",
    )
    ctx = FakeCtx("m")
    log = asked(ScriptedLLM(describe=lambda c: reply), data, ["RemoteWork"], ctx)
    v = var(data, "RemoteWork")
    assert "Hybrid" in v["missing_values"] and v["missing_source"] == "researcher"
    assert next(x for x in v["values"] if x["value"] == "Hybrid")["missing"] is True
    assert "researcher_fields" in v and any("missing values set" in g for g in log.gaps)
    assert DataCard.model_validate(data).decisions[0].label == "Treat Hybrid as missing"


def test_other_answer_changes_no_value_and_keeps_the_typed_text(data):
    with_work_exp(data)
    ctx = FakeCtx("other", text="typed")
    asked(ScriptedLLM(describe=lambda c: question(["WorkExp"])), data, ["WorkExp"], ctx)
    assert data["decisions"][0]["note"] == "typed" and var(data, "WorkExp")["blank_means"] is None


def test_open_question_with_unknown_variable_is_dropped(data):
    ctx = FakeCtx()
    log = asked(ScriptedLLM(describe=lambda c: question(["Nope"])), data, ["RemoteWork"], ctx)
    assert ctx.asked == [] and data["decisions"] == []
    assert len(log.gaps) == 1 and "unknown variable" in log.gaps[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"recommended": "x"},
        {"variables": ["JobSat", "RemoteWork"]},  # blank_is_zero needs one variable
        {"options": [{"id": "a", "label": "A", "effect": "keep"}]},
        {"options": [{"id": "a", "label": "A", "effect": "guess"}] * 2},
        {"options": [{"id": "other", "label": "A", "effect": "keep"}] * 2},
    ],
)
def test_malformed_open_questions_are_dropped_with_a_gap(data, changes):
    ctx = FakeCtx()
    reply = question(["JobSat"])
    reply["open_questions"][0].update(changes)
    log = asked(ScriptedLLM(describe=lambda c: reply), data, ["JobSat"], ctx)
    assert ctx.asked == [] and len(log.gaps) == 1


def test_at_most_three_questions_are_asked(data):
    reply = question(["JobSat"])
    reply["open_questions"] = [
        {**reply["open_questions"][0], "question": f"Question number {i}?", "variables": [n]}
        for i, n in enumerate(["JobSat", "YearsCode", "RemoteWork", "Comment"])
    ]
    ctx = FakeCtx("keep")
    log = asked(ScriptedLLM(describe=lambda c: reply), data, ["JobSat"], ctx)
    assert len(ctx.asked) == 3 and len(data["decisions"]) == 3
    assert any("not asked" in g for g in log.gaps)


def test_a_settled_question_is_not_asked_again(data):
    with_work_exp(data)
    data["decisions"] = [
        {"question": "Is a blank WorkExp zero?", "variables": ["WorkExp"], "option": "zero",
         "label": "Zero", "note": "", "by": "researcher"}
    ]  # fmt: skip
    ctx = FakeCtx()
    asked(
        ScriptedLLM(describe=lambda c: question(["WorkExp"], question="Reworded?")),
        data,
        ["WorkExp"],
        ctx,
    )
    assert ctx.asked == [] and len(data["decisions"]) == 1


def test_hints_name_blank_labels_and_non_answer_levels(data):
    with_work_exp(data)
    remote = var(data, "RemoteWork")
    remote["values"].insert(0, {"value": "I don’t know", "label": None, "count": 12})
    llm = ScriptedLLM()
    batch(llm, data, ["WorkExp", "RemoteWork"])
    user = llm.calls[0].user
    assert "WorkExp: its label says a zero answer is left blank" in user
    assert "RemoteWork: level I don’t know is not an answer" in user
    clean = ScriptedLLM()
    batch(clean, data, ["JobSat"])
    assert "Hints (points you may ask about):" in clean.calls[0].user
    assert "RemoteWork" not in clean.calls[0].user.split("Variables:")[0]


def test_settled_decisions_enter_the_prompt(data):
    settled = [{"question": "Is a blank zero?", "label": "Zero", "note": "yes"}]
    llm = ScriptedLLM()
    log = describe.Log()
    describe.describe_batch(host(llm), llm, data, ["JobSat"], "", log, settled)
    assert "Is a blank zero? -> Zero (yes)" in llm.calls[0].user


def test_an_asked_question_names_its_variable():
    from logos_dataset.steps.describe import _with_variables

    by_name = {"AIThreat": {"label": "Do you believe AI is a threat to your job?"}}
    asked = _with_variables("How should 'I'm not sure' be treated?", ["AIThreat"], by_name)
    assert asked.endswith("Variable: AIThreat (Do you believe AI is a threat to your job?)")
    assert _with_variables("Is AIThreat ordinal?", ["AIThreat"], by_name) == "Is AIThreat ordinal?"


# -- calls are logged and replayed -----------------------------------------------------------


class Paused(Exception):
    pass


class StepContext(Host):
    """What ``describe.run`` reads of a step context."""

    def __init__(self, data, settings, llm, logs):
        super().__init__(llm, settings, logs)
        self.attempt = 1
        self.params = {}
        self.request = SimpleNamespace(inputs=SimpleNamespace(feedback=[]))
        self._data = data

    def checkpoint(self):
        pass

    def exists(self, step, name):
        return False

    def read_json(self, step, name):
        return copy.deepcopy(self._data)

    def clear_agent_state(self, step):
        pass


def test_a_rerun_after_a_pause_mid_loop_calls_the_model_only_for_the_unfinished_batches(
    data, settings, tmp_path, monkeypatch
):
    settings = settings.model_copy(update={"describe_batch": 2})
    batches = -(-len(data["variables"]) // 2)
    assert batches >= 3
    llm, logs = ScriptedLLM(), DirectoryLogStore(tmp_path)
    run_batch, started = describe.describe_batch, []

    def pausing(*args, **kwargs):
        if len(started) == 2:  # a pause between two batches
            raise Paused
        started.append(args[3])
        return run_batch(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(describe, "describe_batch", pausing)
        with pytest.raises(Paused):
            describe.run(StepContext(data, settings, llm, logs))
    assert len(llm.of("describe")) == 2
    out = describe.run(StepContext(data, settings, llm, logs)).outputs
    assert len(llm.of("describe")) == batches and len(llm.of("dataset")) == 1
    log = out[describe.DESCRIBE]
    assert len(log["replies"]) == batches + 1 and log["errors"] == [] and log["gaps"] == []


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
    assert var(data, "RemoteWork")["measure"] == "ordinal" and log.gaps == []
    errors = log.repairs[0]["errors"]["RemoteWork"]
    assert len(errors) >= 1 and all("; " not in e for e in errors)  # one entry per error


def test_a_provider_error_on_the_repair_keeps_the_first_tries_valid_fields(data):
    llm = ScriptedLLM(describe=first_try_then(RuntimeError("boom")))
    log = batch(llm, data, ["JobSat", "RemoteWork"])
    assert var(data, "JobSat")["description"] == "How satisfied the respondent is"
    assert var(data, "RemoteWork")["measure"] == "nominal"
    assert [g.split(":")[1].strip() for g in log.gaps] == ["RemoteWork"] and log.errors


def test_scale_missing_code_recomputes_the_summary(settings):
    from logos_dataset.reading import Loaded

    ages = [str(20 + i % 40) + ".0" for i in range(300)] + ["-99.0"] * 90
    frame = pd.DataFrame({"age": ages})
    loaded = Loaded(frame=frame, source=DataSource(filename="t.csv", format="csv", sha256="0" * 64))
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(loaded.frame))
    data = json.loads(card.model_dump_json())
    before = var(data, "age")["summary"]
    assert var(data, "age")["measure"] == "scale" and before["min"] == -99
    log = describe.Log()
    edits = [{"name": "age", "field": "missing_values", "value": ["-99"]}]
    describe._apply_edits(data, edits, log, describe.Table(loaded, settings))
    after = var(data, "age")["summary"]
    assert after["n_missing"] == before["n_missing"] + 90
    assert after["min"] > 0 and after["mean"] is not None
    assert len(log.gaps) == 1 and "recomputed" in log.gaps[0] and log.edits


def test_a_scale_code_listed_without_a_count_is_still_recomputed(settings):
    from logos_dataset.reading import Loaded

    ages = [str(20 + i % 40) + ".0" for i in range(300)] + ["-99.0"] * 3
    frame = pd.DataFrame({"age": ages})
    loaded = Loaded(frame=frame, source=DataSource(filename="t.csv", format="csv", sha256="0" * 64))
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(loaded.frame))
    data = json.loads(card.model_dump_json())
    # a level listed while the variable was categorical, its count hidden below min_cell
    var(data, "age")["values"] = [{"value": "-99", "count": None, "missing": False}]
    log = describe.Log()
    edits = [{"name": "age", "field": "missing_values", "value": ["-99"]}]
    describe._apply_edits(data, edits, log, describe.Table(loaded, settings))
    assert var(data, "age")["missing_values"] == ["-99"]
    assert var(data, "age")["summary"]["min"] > 0 and "recomputed" in log.gaps[0]


def test_a_scale_code_absent_from_the_column_is_rejected(settings):
    from logos_dataset.reading import Loaded

    frame = pd.DataFrame({"age": [f"{20 + i % 40}.0" for i in range(300)]})
    loaded = Loaded(frame=frame, source=DataSource(filename="t.csv", format="csv", sha256="0" * 64))
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(loaded.frame))
    data = json.loads(card.model_dump_json())
    log = describe.Log()
    edits = [{"name": "age", "field": "missing_values", "value": ["-99"]}]
    describe._apply_edits(data, edits, log, describe.Table(loaded, settings))
    assert var(data, "age")["missing_values"] == [] and "not applied" in log.gaps[0]


def design_data():
    n = 12
    variables = [
        ("w", "numeric", "single", {"min": 0.5, "n_distinct": 5, "n_missing": 0}),
        ("zero_w", "numeric", "single", {"min": 0, "n_distinct": 5, "n_missing": 0}),
        ("text_w", "string", "single", {"min": None, "n_distinct": 5, "n_missing": 0}),
        ("psu", "string", "single", {"n_distinct": 4, "n_missing": 0}),
        ("stratum", "string", "single", {"n_distinct": 2, "n_missing": 3}),
        ("one", "string", "single", {"n_distinct": 1, "n_missing": 0}),
        ("note", "string", "free_text", {"n_distinct": 12, "n_missing": 0}),
    ]
    return {
        "gaps": [],
        "variables": [
            {
                "name": name,
                "type": vtype,
                "kind": kind,
                "summary": {"n_valid": n - s["n_missing"], **s},
            }
            for name, vtype, kind, s in variables
        ],
    }


def design_edit(name, value):
    return {"name": name, "field": "design", "value": value}


def test_a_design_edit_sets_replaces_and_clears_a_slot():
    data, log = design_data(), describe.Log()
    assert "design" not in data
    describe._apply_edits(data, [design_edit("w", "weight"), design_edit("psu", "cluster")], log)
    assert data["design"] == {"weight": "w", "cluster": "psu", "strata": None}
    describe._apply_edits(data, [design_edit("stratum", "cluster")], log)
    assert data["design"] == {"weight": "w", "cluster": "stratum", "strata": None}
    describe._apply_edits(data, [design_edit("psu", "strata")], log)
    assert data["design"]["strata"] == "psu"
    describe._apply_edits(data, [design_edit("psu", "cluster")], log)
    assert data["design"] == {"weight": "w", "cluster": "psu", "strata": None}
    log = describe.Log()
    describe._apply_edits(data, [design_edit("w", None), design_edit("psu", None)], log)
    assert "design" not in data and log.gaps == []


@pytest.mark.parametrize(
    ("name", "slot"),
    [
        ("zero_w", "weight"),
        ("text_w", "weight"),
        ("one", "cluster"),
        ("one", "strata"),
        ("note", "cluster"),
        ("psu", "bogus"),
        ("nope", "weight"),
    ],
)
def test_an_invalid_design_edit_is_refused_with_a_gap(name, slot):
    data, log = design_data(), describe.Log()
    describe._apply_edits(data, [design_edit(name, slot)], log)
    assert "design" not in data
    assert len(log.gaps) == 1 and log.gaps[0].startswith(f"describe: {name}: edit of design")


def test_a_design_variable_with_empty_cells_adds_a_gap_that_clearing_removes():
    data, log = design_data(), describe.Log()
    describe._apply_edits(data, [design_edit("stratum", "strata")], log)
    gap = "describe: stratum: rows with no strata are left out of every analysis"
    assert log.gaps == [gap]
    data["gaps"] = list(log.gaps)
    describe._apply_edits(data, [design_edit("stratum", None)], describe.Log())
    assert data["gaps"] == []


def test_a_design_edit_reaches_the_validated_card(data):
    log = describe.Log()
    describe._apply_edits(data, [design_edit("RemoteWork", "cluster")], log)
    assert DataCard.model_validate(data).design.cluster == "RemoteWork"
    assert log.gaps == ["describe: RemoteWork: rows with no cluster are left out of every analysis"]


def test_a_unit_is_collected_and_one_over_the_limit_is_dropped(data):
    llm = ScriptedLLM(describe=lambda c: item(unit="years", description="d"))
    assert batch(llm, data, ["RemoteWork"]).units == {"RemoteWork": "years"}
    too_long = ScriptedLLM(describe=lambda c: item(unit="y" * 41, description="d"))
    log = batch(too_long, data, ["RemoteWork"])
    assert log.units == {} and any("unit" in gap for gap in log.gaps)
