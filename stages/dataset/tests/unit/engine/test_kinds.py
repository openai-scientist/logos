"""A model names the kind of a column; code keeps the limits of each kind, checks that the kind
fits the values and, when few values lie outside, sets them to missing with a step that can be
undone. A question variable keeps its values and gets a sensitivity request."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from logos_dataset import derived, describe, handoff, kinds, mapping
from logos_dataset.data.kind_library import BY_NAME
from logos_dataset.tools import dictionary
from logos_dataset.workspace import put, question_rows
from tests.support import call, mapped, meanings, pair, per_batch, prepared

AGES = [20 + (i % 40) for i in range(600)]


def _frame(**columns):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    for name, values in columns.items():
        frame[name] = values
    return frame.to_csv(index=False).encode()


@pytest.fixture
def state(tmp_path):
    ages = list(AGES)
    ages[3] = ages[7] = 250  # two of 600 values: under one percent
    ctx, ws = prepared(tmp_path, primary=_frame(Age=ages, Score=ages))
    meanings(ws)
    return ctx, ws


def _steps(ws):
    return [s for s in derived.recipe_steps(ws) if (s.check_id or "").startswith("kind:")]


def test_an_outcome_keeps_its_values_and_asks_for_the_analysis_both_ways(tmp_path):
    jobs = [1 + (i % 10) for i in range(600)]
    jobs[5] = 150  # one value above the scale of a percent
    ctx, ws = prepared(tmp_path, primary=_frame(JobSat=jobs))
    mapped(ctx, ws)
    assert {r["column"] for r in question_rows(ws) if r["kind"] == "outcome"} == {"JobSat"}
    kinds.store(ctx, ws, {"JobSat": "percent"})
    assert kinds.records(ws)["JobSat"]["fix"] == "applied"
    assert _steps(ws) == []  # the main version cuts no value of the question
    (request,) = [r for r in derived.sensitivity_requests(ws) if r.id == "kind:JobSat"]
    assert request.rule == {"kind": "range", "params": {"min": 0, "max": 100}}
    assert request.kind == "unconfirmed_rule"
    # code changed no value, so there is nothing to undo and the request cannot be dropped
    assert "JobSat" not in kinds.undoable(ws)
    assert call(ctx, ws, "undo_kind_fix", column="JobSat")["check"] != "accepted"
    assert any(r.id == "kind:JobSat" for r in derived.sensitivity_requests(ws))


def test_a_number_a_model_writes_never_becomes_a_limit(state, monkeypatch):
    ctx, ws = state

    def batch(ctx, client, card, names, notes, log):
        for name in names:
            v = next(x for x in card["variables"] if x["name"] == name)
            v["description"] = "ages from 0 to 300 years" if name == "Age" else "a column"
            log.answered.add(name)
            log.time_axes[name] = "unknown"
            if name == "Age":
                log.kinds[name] = "age_years"

    monkeypatch.setattr(mapping, "draft", lambda c, w: None)  # the map draft is a model call
    monkeypatch.setattr(describe, "describe_batches", per_batch(batch))
    monkeypatch.setattr(describe, "dataset_fields", lambda *a, **k: None)
    monkeypatch.setattr(dictionary, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    rows = [{**r, "meaning": ""} if r["column"] == "Age" else r for r in ws.get("dictionary")]
    put(ws, "dictionary", rows)
    call(ctx, ws, "describe_columns", columns=["Age"])
    check = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "kind:Age")
    assert check["params"] == {"min": 0, "max": BY_NAME["age_years"].high}
    snapshot = handoff.build_snapshot(ws)
    row = next(r for r in snapshot.dictionary if r["column"] == "Age")
    assert row["semantic_type"] == "age_years"
