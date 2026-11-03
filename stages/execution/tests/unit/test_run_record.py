"""The run record: when the run started, one run per program, one attempt per execution of it and
how each attempt ended, and the real lockfile of the environment."""

import hashlib
from pathlib import Path

import pytest

from logos_execution import programs
from logos_execution.workspace import mapping, plan_of
from tests.support import world

REPO = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("record"))


def test_every_program_is_one_run_with_one_succeeded_attempt_and_real_times(w):
    _, ws = world.prepared(w)
    record = mapping(ws, "run_record")
    entries = {s.entry_id for s in programs.slots(plan_of(ws), sensitivity=True)}
    assert {r["run_id"] for r in record["runs"]} == entries
    assert len(record["runs"]) == len(entries)
    assert {r["status"] for r in record["runs"]} == {"completed"}
    attempts = {a["run_id"]: a for a in record["attempts"]}
    assert len(record["attempts"]) == len(entries) == len(attempts)
    for attempt in attempts.values():
        assert attempt["exit_reason"] == "succeeded" and attempt["retry_index"] == 0
        assert record["started_at"] <= attempt["started_at"] <= attempt["ended_at"]
    assert {r["envelope"] for r in record["runs"]} == {"confirmatory", "robustness"}


def test_the_environment_holds_the_real_sha_of_the_lockfile(w):
    _, ws = world.prepared(w)
    (environment,) = mapping(ws, "run_record")["environments"]
    assert environment["lockfile"] == "uv.lock"
    assert (
        environment["lockfile_sha256"]
        == hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest()
    )
    assert set(environment["lockfile_sha256"]) != {"0"}
    assert environment["packages"] > 0 and environment["runtime"].startswith("CPython")
    assert environment["hardware"] and environment["os"]


def test_a_retry_adds_an_attempt_to_the_same_run(w, monkeypatch):
    real = programs.program_result

    def failing(program, *args, **kwargs):
        if program.experiment_id == "H2-main":
            raise RuntimeError("singular matrix")
        return real(program, *args, **kwargs)

    monkeypatch.setattr(programs, "program_result", failing)
    ctx, ws = world.prepared(w)
    before = mapping(ws, "run_record")
    (run,) = [r for r in before["runs"] if r["run_id"] == "H2-main"]
    assert run["status"] == "failed"
    assert run["status_reason"] == "the computation raised RuntimeError"
    monkeypatch.setattr(programs, "program_result", real)
    assert world.call(ctx, ws, "rerun_program", entry_id="H2-main")["ok"]
    after = mapping(ws, "run_record")
    assert len(after["runs"]) == len(before["runs"])
    attempts = [a for a in after["attempts"] if a["run_id"] == "H2-main"]
    assert [(a["retry_index"], a["exit_reason"]) for a in attempts] == [
        (0, "error"),
        (1, "succeeded"),
    ]
    assert [a["attempt_id"] for a in attempts] == ["H2-main-attempt-1", "H2-main-attempt-2"]
    (run,) = [r for r in after["runs"] if r["run_id"] == "H2-main"]
    assert run["status"] == "completed" and run["status_reason"] is None


@pytest.mark.parametrize(
    ("error", "reason"),
    [(MemoryError(), "out_of_memory"), (TimeoutError(), "timeout"), (ValueError(), "error")],
)
def test_an_attempt_ends_with_the_reason_its_exception_gives(w, monkeypatch, error, reason):
    def broken(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(programs, "program_result", broken)
    _, ws = world.prepared(w)
    attempts = [a for a in mapping(ws, "run_record")["attempts"] if a["run_id"] == "H1-main"]
    assert [a["exit_reason"] for a in attempts] == [reason]


def test_a_program_the_run_could_not_derive_is_a_skipped_run_with_no_attempt(w, monkeypatch):
    def missing(*_args, **_kwargs):
        raise programs.NotDerived("the negative control was not derived")

    monkeypatch.setattr(programs, "compute", missing)
    _, ws = world.prepared(w)
    record = mapping(ws, "run_record")
    (run,) = [r for r in record["runs"] if r["run_id"] == "H1-main"]
    assert run["status"] == "skipped" and "not derived" in run["status_reason"]
    assert not [a for a in record["attempts"] if a["run_id"] == "H1-main"]
