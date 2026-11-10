"""A long computation over a table tells the researcher it is still going."""

from __future__ import annotations

import threading

import pandas as pd
import pytest
from logos_contract import TableCall
from logos_engine import StepError

from logos_dataset import progress, tables
from logos_dataset.engine import build_spec
from tests.support import prepared


def _ctx(tmp_path):
    frame = pd.DataFrame({"a": range(50), "b": range(50)})
    primary = frame.to_csv(index=False).encode()
    return prepared(tmp_path, validation=False, primary=primary, fresh=True)


def _slow(monkeypatch, until: threading.Event) -> None:
    monkeypatch.setattr(tables, "answer_screened", lambda *_args: until.wait(5) and [{}])


def test_the_stage_declares_the_progress_event():
    assert progress.PROGRESS in build_spec().activity_types


def test_a_long_computation_reports_while_it_runs_and_when_it_ends(tmp_path, monkeypatch):
    ctx, ws = _ctx(tmp_path)
    ctx.settings = ctx.settings.model_copy(update={"progress_every_seconds": 0.02})
    ctx.emitted.clear()
    done = threading.Event()
    _slow(monkeypatch, done)
    threading.Timer(0.2, done.set).start()
    tables.answered(ctx, ws, "primary", [TableCall(op="screening", args={})])
    states = [payload["state"] for kind, payload, _ in ctx.emitted if kind == progress.PROGRESS]
    assert states[0] == "running" and states[-1] == "done" and len(states) >= 3
    assert all(payload["task"] == "screening" for _, payload, _ in ctx.emitted)
    words = ctx.emitted[0][2]
    assert "screening" not in words and "checking" in words.lower()  # plain words, no op name
    assert not any(ctx.emit_checks)  # never a point where the run can pause


def test_a_short_computation_says_nothing(tmp_path):
    ctx, ws = _ctx(tmp_path)
    ctx.settings = ctx.settings.model_copy(update={"progress_every_seconds": 30.0})
    ctx.emitted.clear()
    tables.answered(ctx, ws, "primary", [TableCall(op="hash", args={})])
    assert ctx.emitted == []


def test_a_computation_that_fails_stops_reporting_and_goes_on_failing(tmp_path, monkeypatch):
    ctx, ws = _ctx(tmp_path)
    ctx.settings = ctx.settings.model_copy(update={"progress_every_seconds": 0.02})
    ctx.emitted.clear()

    def failing(*_args):
        threading.Event().wait(0.1)
        raise StepError("RUNNER_FAILED", "the runner failed")

    monkeypatch.setattr(tables, "answer_screened", failing)
    with pytest.raises(StepError):
        tables.answered(ctx, ws, "primary", [TableCall(op="screening", args={})])
    assert ctx.emitted[-1][1]["state"] == "done"
    after = len(ctx.emitted)
    threading.Event().wait(0.1)
    assert len(ctx.emitted) == after  # the reporting thread ended with the computation
