import json

import pytest
from logos_contract import CONTRACT_VERSION, FailureInfo, Phase, RunCreateRequest

from logos_engine.store import RunRecord, RunStore, StepManifest, sha256
from logos_engine.testing.harness import MODEL_KEY, keys

STEPS = ["a", "b"]


def _store(tmp_path):
    request = RunCreateRequest.model_validate(
        {
            "contract_version": CONTRACT_VERSION,
            "platform_run_id": "p",
            "stage_run_id": "s",
            "stage_key": "x",
            "interaction_mode": "auto",
            "token_budget": 1000,
            "callback_url": "http://p/cb",
            **keys(),
        }
    )
    record = RunRecord(engine_run_id="run-1", stage_run_id="s", mode="auto")
    return RunStore.create(tmp_path, request, record, STEPS)


def test_request_is_stored_without_keys(tmp_path):
    store = _store(tmp_path)
    text = (store.path / "request.json").read_text()
    assert MODEL_KEY not in text and "ts-secret-456" not in text
    assert RunStore(store.path, STEPS).request.stage_run_id == "s"


def test_manifest_is_valid_until_an_input_or_output_changes(tmp_path):
    store = _store(tmp_path)
    out_a = store.write_output("a", "x.json", {"v": 1})
    store.write_manifest(StepManifest(step="a", attempt=1, outputs={"x.json": out_a}))
    dep = sha256(store.read_output("a", "x.json"))
    out_b = store.write_output("b", "y.md", "hello")
    store.write_manifest(
        StepManifest(step="b", attempt=1, inputs={"a/x.json": dep}, outputs={"y.md": out_b})
    )
    assert store.valid("a") and store.valid("b")
    store.write_output("a", "x.json", {"v": 2})  # upstream output changed
    assert store.valid("a") is None  # its own recorded hash no longer matches
    store.write_manifest(
        StepManifest(
            step="a", attempt=1, outputs={"x.json": sha256(store.read_output("a", "x.json"))}
        )
    )
    assert store.valid("a") and store.valid("b") is None  # b read the old a/x.json


def test_event_sequence_is_monotonic_across_reopen(tmp_path):
    store = _store(tmp_path)
    seen = []
    store.subscribe(seen.append)
    store.append_event("run.cancelled", phase="cancelled")
    store.append_event("run.cost", payload={})
    reopened = RunStore(store.path, STEPS)
    event = reopened.append_event("run.cost", payload={})
    assert [e.source_seq for e in seen] == [1, 2] and event.source_seq == 3
    assert [e.source_seq for e in reopened.events(1, 10)] == [2, 3]


def test_terminal_commit_recovers_state_and_event_together(tmp_path, monkeypatch):
    store = _store(tmp_path)
    recover = store._recover_terminal_commit
    journal = store.path / "terminal.commit.json"

    def interrupted_recovery():
        if journal.exists():
            raise OSError("simulated interruption")
        recover()

    monkeypatch.setattr(store, "_recover_terminal_commit", interrupted_recovery)
    with pytest.raises(OSError, match="simulated interruption"):
        store.finish(Phase.failed, FailureInfo(code="STEP_FAILED", message="failed"))

    reopened = RunStore(store.path, STEPS)
    assert reopened.record.phase == Phase.failed
    assert reopened.record.failure.code == "STEP_FAILED"
    failed = [event for event in reopened.events(0, 10) if event.type == "run.failed"]
    assert len(failed) == 1 and failed[0].payload["code"] == "STEP_FAILED"
    assert not journal.exists()


def test_bad_failed_record_gets_generic_failure_and_terminal_event(tmp_path):
    store = _store(tmp_path)
    store.update(phase=Phase.failed, failure=None)

    store.ensure_failed_terminal()

    assert store.record.failure.code == "ENGINE_ERROR"
    failed = [event for event in store.events(0, 10) if event.type == "run.failed"]
    assert len(failed) == 1 and failed[0].payload["code"] == "ENGINE_ERROR"


def test_a_torn_last_event_line_is_ignored(tmp_path):
    store = _store(tmp_path)
    store.append_event("run.cost", payload={})
    with open(store.path / "events.jsonl", "ab") as f:
        f.write(b'{"source_seq": 2, "ty')
    assert [e.source_seq for e in RunStore(store.path, STEPS).events(0, 10)] == [1]
    assert json.loads((store.path / "run.json").read_text())["engine_run_id"] == "run-1"
