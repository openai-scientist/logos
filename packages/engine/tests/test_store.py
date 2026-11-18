import json

import pytest
from logos_contract import CONTRACT_VERSION, FailureInfo, Phase, RunCreateRequest

from logos_engine.host import DirectoryLogStore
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


def test_atomic_write_leaves_no_temp_files(tmp_path):
    store = _store(tmp_path)
    store.write_output("a", "x.md", "text")
    assert [p.name for p in store.step_dir("a").iterdir()] == ["x.md"]


def test_archive_copies_and_invalidates(tmp_path):
    store = _store(tmp_path)
    digest = store.write_output("a", "x.md", "v1")
    store.write_manifest(StepManifest(step="a", attempt=1, outputs={"x.md": digest}))
    store.archive(["a"], 1)
    assert (store.path / "attempts" / "1" / "steps" / "01-a" / "x.md").read_text() == "v1"
    assert store.valid("a") is None and store.output_exists("a", "x.md")


def test_archive_moves_the_agent_logs_to_the_attempt_so_the_step_samples_again(tmp_path):
    store = _store(tmp_path)
    store.write_manifest(StepManifest(step="a", attempt=1, outputs={}))
    logs = DirectoryLogStore(store.step_dir("a"))
    logs.append("picker", {"op": "invoke_agent"})
    logs.append("picker", {"op": "done"})
    store.archive(["a"], 1)
    assert logs.read("picker") == []  # the step reruns with a fresh log
    assert list(store.step_dir("a").glob("agent-*.log.jsonl")) == []
    kept = DirectoryLogStore(store.path / "attempts" / "1" / "steps" / "01-a")
    assert [r["op"] for r in kept.read("picker")] == ["invoke_agent", "done"]


def test_adopted_steps_bring_their_agent_logs_for_the_evals(tmp_path):
    prior = _store(tmp_path / "prior")
    digest = prior.write_output("a", "x.md", "v1")
    prior.write_manifest(StepManifest(step="a", attempt=1, outputs={"x.md": digest}))
    DirectoryLogStore(prior.step_dir("a")).append("picker", {"op": "done", "stopped": "finished"})
    (prior.step_dir("a") / "agent-picker.json").write_text("{}")  # an old saved state stays behind

    fresh = _store(tmp_path / "fresh")
    assert fresh.adopt_finished_steps(prior) == ["a"]
    assert DirectoryLogStore(fresh.step_dir("a")).read("picker")[0]["stopped"] == "finished"
    assert not (fresh.step_dir("a") / "agent-picker.json").exists()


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


def test_feedback_from_a_later_step_does_not_make_a_step_stale(tmp_path):
    store = _store(tmp_path)
    review = store.write_output("b", "findings.json", {"n": 1})
    feedback = sha256(store.read_output("b", "findings.json"))
    out = store.write_output("a", "x.md", "draft")
    store.write_manifest(
        StepManifest(
            step="a", attempt=2, inputs={"b/findings.json": feedback}, outputs={"x.md": out}
        )
    )
    store.write_output("b", "findings.json", {"n": 2})  # the review reran and wrote anew
    assert review and store.valid("a")


def test_write_atomic_retries_a_transient_permission_error(tmp_path, monkeypatch):
    import os

    from logos_engine import store as module

    real, calls = os.replace, []

    def flaky(source, target):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("held by reader")
        real(source, target)

    monkeypatch.setattr(module.os, "replace", flaky)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    module.write_atomic(tmp_path / "a.json", b"{}")
    assert (tmp_path / "a.json").read_bytes() == b"{}" and len(calls) == 3


def test_write_atomic_gives_up_on_a_persistent_permission_error(tmp_path, monkeypatch):
    import pytest

    from logos_engine import store as module

    def locked(source, target):
        raise PermissionError("held by reader")

    monkeypatch.setattr(module.os, "replace", locked)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        module.write_atomic(tmp_path / "a.json", b"{}")
    assert not list(tmp_path.glob(".tmp-*"))


def _events_by_full_parse(path, after, limit):
    """The plain reading of events.jsonl: validate every line, keep those above ``after``."""
    from logos_contract import EventEnvelope

    found = []
    for line in (path / "events.jsonl").read_bytes().splitlines():
        try:
            event = EventEnvelope.model_validate_json(line)
        except ValueError:
            continue
        if event.source_seq > after:
            found.append(event)
            if len(found) >= limit:
                break
    return found


def _messy_log(tmp_path):
    """A log with every kind of line a crash or a hand edit can leave: a line torn in the middle,
    an empty line, a line whose keys are in another order, a line that names a sequence but is
    not a valid event, a repeated sequence, and a torn last line without a newline."""
    from logos_contract import EventClass

    store = _store(tmp_path)
    for n in range(6):
        store.append_event(
            "x.note", klass=EventClass.activity, step_key="a", actor="agent", summary=f"e{n}"
        )
    lines = (store.path / "events.jsonl").read_bytes().splitlines()
    reordered = json.loads(lines[4])
    reordered = {"type": reordered.pop("type"), **reordered}
    messy = [
        lines[0],
        lines[1][:30],
        lines[1],
        b"",
        lines[2],
        b'{"source_seq": 9, "type": "not.an.event"}',
        json.dumps(reordered).encode(),
        lines[3],
        lines[5],
        lines[2],
        lines[4][:40],
    ]
    (store.path / "events.jsonl").write_bytes(b"\n".join(messy))
    return store


def _wire(events):
    return [e.model_dump(mode="json", by_alias=True) for e in events]


def test_events_match_a_full_parse_for_every_cursor_and_limit(tmp_path):
    store = _messy_log(tmp_path)
    for after in range(10):
        for limit in range(1, 12):
            expected = _wire(_events_by_full_parse(store.path, after, limit))
            assert _wire(RunStore(store.path, STEPS).events(after, limit)) == expected
            for prior_after in range(10):
                for prior_limit in (1, 2, 5, 100):
                    reader = RunStore(store.path, STEPS)
                    reader.events(prior_after, prior_limit)
                    assert _wire(reader.events(after, limit)) == expected, (prior_after, after)


def test_events_read_while_the_log_grows_match_a_full_parse(tmp_path):
    from logos_contract import EventClass

    store = _store(tmp_path)
    cursor, delivered = 0, []
    for n in range(25):
        store.append_event(
            "x.note", klass=EventClass.activity, step_key="a", actor="agent", summary=f"e{n}"
        )
        if n == 10:  # a half-written line appears, then the line is completed
            with open(store.path / "events.jsonl", "ab") as handle:
                handle.write(b'{"source_seq": 99')
            assert _wire(store.events(cursor, 3)) == _wire(
                _events_by_full_parse(store.path, cursor, 3)
            )
            with open(store.path / "events.jsonl", "ab") as handle:
                handle.write(b"}\n")
        batch = store.events(cursor, 3)
        assert _wire(batch) == _wire(_events_by_full_parse(store.path, cursor, 3))
        delivered += batch
        cursor = batch[-1].source_seq if batch else cursor
    assert [e.source_seq for e in delivered] == list(range(1, 26))
    assert RunStore(store.path, STEPS).last_seq == store.last_seq == 25
