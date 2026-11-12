"""Code makes the mechanical calls of the dictionary and the recipe; one model call per batch of
columns, in the order of the file, proposes the meanings, units and time axes."""

from __future__ import annotations

import threading
import time

import pytest

from logos_dataset import describe, items, mapping, progress
from logos_dataset.tools import dictionary
from logos_dataset.workspace import dictionary_of, row_of
from tests.fakes import ScriptedLLM, host
from tests.support import (
    call,
    confirmed,
    mapped,
    one_check,
    per_batch,
    prepared,
    stated,
    with_codebook,
    with_row,
)

COLUMNS = ["ResponseId", "Employment", "RemoteWork", "JobSat", "YearsCode", "WorkExp", "Pay"]


class Model:
    """A describe step that answers from a table of its own, in batches, and keeps each batch.

    With ``side_by_side`` the first batches that many wait inside the call until all of them are
    there, and the batch of the first column ends after the batch of the last one, so a run that
    does not wait for the model side by side fails, and so does a run that keeps the records in the
    order in which the batches end."""

    def __init__(self, time_axes=None, units=None, skipped=(), side_by_side=0):
        self.batches: list[list[str]] = []
        self.time_axes = time_axes or {}
        self.units = units or {}
        self.skipped = set(skipped)
        self.side_by_side = side_by_side
        self.most_at_once = 0
        self._inside = 0
        self._lock = threading.Lock()
        self._together = threading.Event()
        self._last_ended = threading.Event()

    def batch(self, ctx, client, card, names, notes, log):
        with self._lock:
            self.batches.append(list(names))
            self._inside += 1
            self.most_at_once = max(self.most_at_once, self._inside)
            if self._inside >= self.side_by_side:
                self._together.set()
        try:
            if self.side_by_side:
                assert self._together.wait(3), "the batches did not wait side by side"
                if COLUMNS[0] in names:
                    assert self._last_ended.wait(3), "the last batch did not end"
            time.sleep(0.02)  # a call that waits: batches that may overlap do
            self._answer(card, names, log)
        finally:
            with self._lock:
                self._inside -= 1
            if COLUMNS[-1] in names:
                self._last_ended.set()

    def _answer(self, card, names, log):
        by_name = {v["name"]: v for v in card["variables"]}
        for name in names:
            if name in self.skipped:
                log.gaps.append(f"describe: {name}: not described")
                continue
            by_name[name]["description"] = f"what {name} holds"
            log.answered.add(name)
            if name in self.units:
                log.units[name] = self.units[name]
            if name in self.time_axes:
                log.time_axes[name] = self.time_axes[name]
        log.replies.append({"call": "describe", "reply": {}})

    def dataset(self, ctx, client, card, log):
        card["unit_of_observation"] = "one survey respondent"


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    # these tests read the order the batches are asked in, which only one at a time keeps
    ctx.settings = ctx.settings.model_copy(update={"describe_parallel": 1})
    return ctx, ws


def _with_model(monkeypatch, ctx, model):
    monkeypatch.setattr(describe, "describe_batches", per_batch(model.batch))
    monkeypatch.setattr(describe, "dataset_fields", model.dataset)
    monkeypatch.setattr(dictionary, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    ctx.drafted = []  # the draft of the map is a model call of its own: no model here
    monkeypatch.setattr(mapping, "draft", lambda c, w: ctx.drafted.append(1))


def _run_by_code(ctx, ws, key):
    found = {"dictionary": items.dictionary_call, "cleaning_recipe": items.requirement_call}[key]
    made = found(ws)
    assert made is not None, f"{key} has no call by code"
    name, args = made
    return call(ctx, ws, name, **args.model_dump())


def test_the_first_description_is_a_call_by_code_and_is_not_made_twice(state, monkeypatch):
    ctx, ws = state
    model = Model(time_axes={"RemoteWork": "before"})
    _with_model(monkeypatch, ctx, model)
    assert items.dictionary_call(ws) == ("describe_columns", items.DescribeArgs())
    _run_by_code(ctx, ws, "dictionary")
    assert describe.ACCESS in ws.get("data_card")["access"]
    assert items.dictionary_call(ws) is None


def test_a_model_that_takes_long_to_describe_is_reported_while_it_runs(state, monkeypatch):
    ctx, ws = state
    ctx.settings = ctx.settings.model_copy(update={"progress_every_seconds": 0.02})
    model = Model()
    _with_model(monkeypatch, ctx, model)
    answer = model.batch

    def slow(*args):
        time.sleep(0.15)
        return answer(*args)

    monkeypatch.setattr(describe, "describe_batches", per_batch(slow))
    ctx.emitted.clear()
    call(ctx, ws, "describe_columns")
    states = [
        payload["state"]
        for kind, payload, _ in ctx.emitted
        if kind == progress.PROGRESS and payload["task"] == progress.DESCRIBING
    ]
    assert states[0] == "running" and states[-1] == "done"


def test_batches_follow_the_order_of_the_file_whatever_order_the_columns_come_in(
    state, monkeypatch
):
    ctx, ws = state
    ctx.settings = ctx.settings.model_copy(update={"describe_batch": 3})
    model = Model()
    _with_model(monkeypatch, ctx, model)
    call(ctx, ws, "describe_columns", columns=list(reversed(COLUMNS)))
    assert model.batches == [COLUMNS[0:3], COLUMNS[3:6], COLUMNS[6:7]]
    model.batches.clear()
    call(ctx, ws, "describe_columns", columns=list(reversed(COLUMNS)))
    assert model.batches == [COLUMNS[0:3], COLUMNS[3:6], COLUMNS[6:7]]


def test_batches_that_wait_side_by_side_leave_the_dictionary_and_the_record_as_one_at_a_time(
    tmp_path, monkeypatch
):
    kept, most = {}, {}
    for parallel in (1, 3):
        (tmp_path / str(parallel)).mkdir()
        ctx, ws = prepared(tmp_path / str(parallel))
        ctx.settings = ctx.settings.model_copy(
            update={"describe_batch": 2, "describe_parallel": parallel}
        )
        model = Model(
            units={"Pay": "USD", "WorkExp": "years"},
            skipped=["JobSat", "Employment"],
            side_by_side=parallel if parallel > 1 else 0,
        )
        _with_model(monkeypatch, ctx, model)
        _run_by_code(ctx, ws, "dictionary")
        kept[parallel] = (dictionary_of(ws), ws.get("data_card")["gaps"], sorted(model.batches))
        most[parallel] = model.most_at_once
    assert kept[3] == kept[1]
    # the records follow the order of the file, not the order in which the batches ended
    described = [g for g in kept[1][1] if g.startswith("describe:")]
    assert described == ["describe: Employment: not described", "describe: JobSat: not described"]
    # the setting is the most calls that wait at once: three batches together, never four
    assert most == {1: 1, 3: 3}


def test_one_call_per_batch_covers_a_wide_table(state, monkeypatch):
    ctx, ws = state
    ctx.settings = ctx.settings.model_copy(update={"describe_batch": 4})
    model = Model()
    _with_model(monkeypatch, ctx, model)
    _run_by_code(ctx, ws, "dictionary")
    every = [r["column"] for r in dictionary_of(ws)]
    assert [n for b in model.batches for n in b] == every
    assert len(model.batches) == -(-len(every) // 4)


def test_a_time_axis_from_the_model_is_marked_model_and_a_blank_one_is_unknown_from_code(
    state, monkeypatch
):
    ctx, ws = state
    _with_model(monkeypatch, ctx, Model(time_axes={"RemoteWork": "before", "JobSat": "after"}))
    _run_by_code(ctx, ws, "dictionary")
    remote, jobsat, pay = (row_of(ws, c) for c in ("RemoteWork", "JobSat", "Pay"))
    assert (remote["time_axis"], remote["source_marks"]["time_axis"]) == ("before", "model")
    assert (jobsat["time_axis"], jobsat["source_marks"]["time_axis"]) == ("after", "model")
    assert (pay["time_axis"], pay["source_marks"]["time_axis"]) == ("unknown", "code")
    assert row_of(ws, "ResponseId").get("time_axis") is None  # a key has no time axis


def test_a_column_the_model_did_not_answer_gets_no_time_axis_and_no_waiver(state, monkeypatch):
    ctx, ws = state
    _with_model(monkeypatch, ctx, Model(skipped={"Pay"}))
    _run_by_code(ctx, ws, "dictionary")
    assert row_of(ws, "Pay").get("time_axis") is None
    assert "Pay" not in [c for w in ws.get("check_waivers") or [] for c in w["columns"]]
    assert "Pay" in items.undescribed(ws)


def test_a_time_axis_already_set_is_kept(state, monkeypatch):
    ctx, ws = state
    claim = {"source": "researcher"}
    with_row(ws, "RemoteWork", time_axis="concurrent", time_claim=claim)
    _with_model(monkeypatch, ctx, Model(time_axes={"RemoteWork": "before"}))
    call(ctx, ws, "describe_columns", columns=["RemoteWork"])
    assert row_of(ws, "RemoteWork")["time_axis"] == "concurrent"
    assert row_of(ws, "RemoteWork")["time_claim"] == claim


def test_a_numeric_column_with_no_unit_from_the_model_gets_a_no_unit_entry(state, monkeypatch):
    ctx, ws = state
    _with_model(monkeypatch, ctx, Model(units={"Pay": "USD", "Bonus": "USD"}))
    _run_by_code(ctx, ws, "dictionary")
    waived = {c for w in ws.get("check_waivers") for c in w["columns"] if w["kind"] == "no_unit"}
    assert waived == {"JobSat", "YearsCode", "WorkExp"}
    assert row_of(ws, "Pay")["unit"] == "USD"
    assert "no unit" not in (items.check_dictionary(ws).reason or "")


def test_an_invalid_time_axis_from_the_model_is_repaired_then_dropped(tmp_path):
    _, ws = prepared(tmp_path)
    card = ws.get("data_card")
    llm = ScriptedLLM(
        describe=lambda c: {"variables": [{"name": "RemoteWork", "time_axis": "early"}]}
    )
    log = describe.Log()
    describe.describe_batch(host(llm), llm, card, ["RemoteWork"], "", log)
    assert [c.repair for c in llm.calls] == [False, True]
    assert "time_axis must be one of" in llm.calls[1].messages[-1]["content"]
    assert "RemoteWork" not in log.time_axes
    assert log.gaps and "time_axis must be one of" in log.gaps[0]


def test_a_valid_time_axis_from_the_model_reaches_the_log(tmp_path):
    _, ws = prepared(tmp_path)
    llm = ScriptedLLM(
        describe=lambda c: {"variables": [{"name": "RemoteWork", "time_axis": "before"}]}
    )
    log = describe.Log()
    describe.describe_batch(host(llm), llm, ws.get("data_card"), ["RemoteWork"], "", log)
    assert log.time_axes == {"RemoteWork": "before"} and "RemoteWork" in log.answered


def _validity_on(ctx, ws, column, low, high):
    with_codebook(ws)
    args = {"kind": "range", "columns": [column], "params": {"min": low, "max": high}}
    one_check(ctx, ws, source_mark="codebook", quote=stated(ws, low, high), **args)
    confirmed(ctx, ws, f"range:{column}")


def test_a_validity_anomaly_of_a_question_variable_gets_its_plan_requirement_by_code(state):
    ctx, ws = state
    mapped(ctx, ws)
    _validity_on(ctx, ws, "JobSat", 1, 5)
    assert "check:range:JobSat" in items.check_cleaning_recipe(ws).reason
    made = items.requirement_call(ws)
    assert made is not None and made[0] == "record_requirement"
    assert (made[1].column, made[1].cites) == ("JobSat", "check:range:JobSat")
    assert _run_by_code(ctx, ws, "cleaning_recipe")["ok"]
    assert "check:range:JobSat" not in (items.check_cleaning_recipe(ws).reason or "")
    assert items.requirement_call(ws) is None


def test_no_call_by_code_for_an_anomaly_of_a_column_outside_the_question(state):
    """Positive control of the test above: the same anomaly before JobSat is a question column."""
    ctx, ws = state
    _validity_on(ctx, ws, "JobSat", 1, 5)
    assert any(a["id"] == "check:range:JobSat" for a in ws.get("anomalies"))
    assert items.requirement_call(ws) is None


def test_the_draft_of_the_question_map_is_made_by_the_description_not_by_a_settle(
    state, monkeypatch
):
    ctx, ws = state
    _with_model(monkeypatch, ctx, Model())
    mapping.settle(ctx, ws)  # the deferred work of the stage makes no model call
    assert ctx.drafted == []
    _run_by_code(ctx, ws, "dictionary")
    assert ctx.drafted == [1]  # written once, when the columns are described
