"""Restart, pause, cancel, outbox and the service key."""

import asyncio
import json
from collections import Counter
from dataclasses import replace

from logos_contract import Phase
from logos_contract.paths import ENGINE_RUN_FINISH

from logos_engine.runtime.manager import MAX_RESTARTS
from logos_engine.spec import Step, StepResult
from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys


async def _until(predicate, timeout=5.0):
    pause = Backoff()
    async with asyncio.timeout(timeout):
        while not predicate():
            await pause()


async def test_restart_pauses_a_running_run_and_resume_reuses_finished_steps(make):
    hooks = SampleHooks(block=asyncio.Event())  # `write` never finishes in the first process
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)

    after = SampleHooks()
    h.spec = sample_spec(after)
    await h.restart()  # the process dies mid-step; the run record still says drafting
    state = await h.state(run_id)
    assert state["phase"] == "paused" and state["pause_reason"] == "interrupted"
    await h.wait_delivered(run_id)
    paused = [e for e in h.platform.of_type("run.phase_changed") if e.payload.get("reason")]
    assert paused[-1].payload == {"from": "drafting", "reason": "interrupted"}

    bare = await h.resume(run_id)  # no keys in memory and none sent
    assert bare.status_code == 409 and bare.json()["code"] == "CREDENTIALS_REQUIRED"
    assert (await h.state(run_id))["phase"] == "paused"

    resumed = await h.resume(run_id, keys())
    assert resumed.status_code == 200
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    assert after.calls == Counter(write=1, review=1)  # collect was checkpointed
    seqs = [e.source_seq for e in h.platform.events]
    assert seqs == list(range(1, len(seqs) + 1))
    assert h.platform.types()[-1] == "run.published"


async def test_pause_stops_at_the_next_checkpoint_and_resume_reruns_the_step(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)
    paused = await h.pause(run_id)
    assert paused.status_code == 200
    hooks.block.set()  # the step reaches ctx.checkpoint() and stops
    state = await h.wait_phase(run_id, "paused")
    assert state["pause_reason"] == "researcher"
    hooks.block = None
    await h.resume(run_id)  # keys are still in memory
    await h.wait_phase(run_id, "published")
    assert hooks.calls == Counter(collect=1, write=2, review=1)


async def test_pause_at_a_gate_then_answer_then_resume(make):
    h = await make()
    run_id = await h.create("light")
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    assert (await h.pause(run_id)).json()["phase"] == "paused"
    await h.answer(run_id, gate["gate_id"])
    assert (await h.state(run_id))["phase"] == "paused"
    await h.resume(run_id)
    await h.wait_phase(run_id, "published")


async def test_cancel_ends_a_running_run_at_once_and_is_idempotent(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)
    cancelled = await h.cancel(run_id)
    assert cancelled.json()["phase"] == "cancelled"
    await h.wait_delivered(run_id)
    assert h.platform.types().count("run.cancelled") == 1
    assert (await h.cancel(run_id)).status_code == 200
    assert h.platform.types().count("run.cancelled") == 1
    closed = await h.resume(run_id, keys())
    assert closed.status_code == 409 and closed.json()["code"] == "RUN_CLOSED"
    assert (await h.pause(run_id)).status_code == 409


async def test_state_repairs_failed_record_without_failure_info(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    store = h.manager.get(run_id).store
    store.update(phase=Phase.failed, failure=None)

    state = await h.state(run_id)

    assert state["phase"] == "failed"
    assert state["failure"]["code"] == "ENGINE_ERROR"
    assert any(event["type"] == "run.failed" for event in (await h.events(run_id)))


async def test_delete_removes_the_run_directory_and_the_run_answers_404(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    directory = h.runs_root / run_id
    fetched = directory / "inputs" / "a1"
    fetched.parent.mkdir(parents=True, exist_ok=True)
    fetched.write_text("one row of the table")
    assert fetched.is_file() and (directory / "run.json").is_file()  # the matcher sees files

    stranger = await h.client.delete(f"/runs/{run_id}", headers={"X-Service-Key": "wrong"})
    assert stranger.status_code == 401 and directory.is_dir()
    deleted = await h.client.delete(f"/runs/{run_id}", headers=h.headers)
    assert deleted.status_code == 200
    assert not directory.exists()
    for call in (
        h.client.get(f"/runs/{run_id}", headers=h.headers),
        h.client.get(f"/runs/{run_id}/events", headers=h.headers),
    ):
        assert (await call).status_code == 404
    again = await h.client.delete(f"/runs/{run_id}", headers=h.headers)
    assert again.status_code == 404 and again.json()["code"] == "RUN_NOT_FOUND"
    assert (await h.client.delete("/runs/run-unknown", headers=h.headers)).status_code == 404

    await h.restart()  # a restart does not bring the run back
    assert (await h.client.get(f"/runs/{run_id}", headers=h.headers)).status_code == 404


async def test_delete_cancels_a_live_run_first(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)
    handle = h.manager.runs[run_id]
    assert handle.alive
    deleted = await h.client.delete(f"/runs/{run_id}", headers=h.headers)
    assert deleted.status_code == 200
    assert not handle.alive and handle.store.record.phase == Phase.cancelled
    assert not (h.runs_root / run_id).exists()
    assert (await h.client.get(f"/runs/{run_id}", headers=h.headers)).status_code == 404
    assert h.manager.active_runs() == 0
    # The stage run is free again: the same stage run creates a new run.
    hooks.block = None
    assert await h.create("auto") != run_id


async def test_cancel_a_run_waiting_at_a_gate(make):
    h = await make()
    run_id = await h.create("light")
    await h.wait_phase(run_id, "awaiting_researcher")
    assert (await h.cancel(run_id)).json()["phase"] == "cancelled"
    assert (await h.state(run_id))["open_gate"] is None


async def test_events_are_delivered_in_order_despite_platform_errors(make):
    h = await make()
    h.platform.fail_event_posts = 2  # the client retries 503 with backoff
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    seqs = [e.source_seq for e in h.platform.events]
    assert seqs == list(range(1, len(seqs) + 1)) and h.platform.event_posts >= 3


async def test_undelivered_events_resume_after_restart(make):
    h = await make(delivery_attempts=2)
    h.platform.fail_event_posts = 10_000  # the Platform is down for the whole run
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")  # delivery never blocks the run
    await h.manager.outbox.wait_idle()
    assert h.platform.events == []
    h.platform.fail_event_posts = 0
    await h.restart()
    await h.wait_delivered(run_id)
    assert h.platform.types()[-1] == "run.published"
    seqs = [e.source_seq for e in h.platform.events]
    assert seqs == list(range(1, len(seqs) + 1))


async def test_a_restart_after_a_deploy_keeps_the_step_list_a_run_was_made_with(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    steps = [s for s in h.spec.steps if s.key != "collect"]  # a deploy removes a step
    steps.append(Step("polish", "Polish", Phase.reviewing, lambda ctx: StepResult()))  # adds one
    h.spec = replace(h.spec, steps=steps)
    await h.restart()
    store = h.manager.runs[run_id].store
    assert store.step_dir("review").name == "03-review"  # still the position it was written at
    assert store.valid("write") is not None and store.valid("review") is not None
    assert store.step_keys == ["collect", "write", "review", "polish"]


async def test_platform_gap_reply_makes_the_outbox_resend(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    total = len(h.platform.events)
    del h.platform.events[3:]  # the Platform holds only events 1..3
    handle = h.manager.get(run_id)
    handle.store.set_delivery(delivered_seq=total)  # but the engine believes all were delivered
    handle.store.append_event("run.cost", payload={})  # a new post reports the gap
    await h.wait_delivered(run_id)
    assert [e.source_seq for e in h.platform.events] == list(range(1, total + 2))


async def test_platform_closing_the_stage_cancels_the_run(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    h.platform.stage_closed = True
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "cancelled")


async def test_service_key_is_required_on_every_route_but_health(make):
    h = await make()
    routes = [
        ("GET", "/capabilities"),
        ("POST", "/runs"),
        ("GET", "/runs/x"),
        ("GET", "/runs/x/events"),
        ("POST", "/runs/x/pause"),
        ("POST", "/runs/x/resume"),
        ("POST", "/runs/x/cancel"),
        ("DELETE", "/runs/x"),
        ("POST", "/runs/x/gates/g"),
    ]
    for method, path in routes:
        for headers in ({"X-Service-Key": "wrong"}, {}):
            response = await h.client.request(method, path, json={}, headers=headers)
            assert response.status_code == 401, (method, path)
            assert response.json()["code"] == "SERVICE_KEY_INVALID"
    health = await h.client.get("/health")
    assert health.status_code == 200 and "checks" not in health.json()
    detailed = await h.client.get("/health", headers=h.headers)
    assert detailed.json()["checks"] == {"config": True}


async def test_the_engine_calls_the_platform_with_the_service_key(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    assert h.platform.bad_key_requests == 0 and h.platform.events


async def test_create_is_idempotent_per_stage_run_and_checks_the_stage_key(make):
    h = await make()
    body = h.create_body("auto", "sr-9")
    first = await h.client.post("/runs", json=body, headers=h.headers)
    again = await h.client.post("/runs", json=body, headers=h.headers)
    assert first.status_code == 201 and again.status_code == 200
    assert again.json()["engine_run_id"] == first.json()["engine_run_id"]
    assert again.json()["created"] is False
    other = h.create_body("auto", "sr-10", stage_key="nope")
    rejected = await h.client.post("/runs", json=other, headers=h.headers)
    assert rejected.status_code == 422 and rejected.json()["code"] == "STAGE_KEY_UNSUPPORTED"
    missing = await h.client.get("/runs/run-unknown", headers=h.headers)
    assert missing.status_code == 404 and missing.json()["code"] == "RUN_NOT_FOUND"


async def test_capabilities_declare_steps_schemas_and_gates(make):
    h = await make()
    caps = (await h.client.get("/capabilities", headers=h.headers)).json()
    assert caps["engine_key"] == "sample" and caps["stage_keys"] == ["sample"]
    assert [s["step_key"] for s in caps["steps"]] == ["collect", "write", "review"]
    primary = [o for o in caps["output_schemas"] if o["primary"]]
    assert [o["schema"] for o in primary] == ["sample.report/v1"]
    assert caps["input_schemas"] == ["sample.brief/v1"]


async def test_a_run_that_keeps_killing_the_engine_ends_failed_at_the_third_restart(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto", stage_run_id="sr-loop")
    other_id = await h.create("auto", stage_run_id="sr-other")
    await _until(lambda: hooks.calls["write"] == 2)

    for restarts in (1, 2):
        hooks = SampleHooks(block=asyncio.Event())
        h.spec = sample_spec(hooks)
        await h.restart(killed=True)
        state = await h.state(run_id)
        assert state["phase"] == "paused" and state["pause_reason"] == "interrupted"
        assert h.manager.runs[run_id].store.record.restarts == restarts
        assert (await h.resume(run_id, keys())).status_code == 200
        await _until(lambda hooks=hooks: hooks.calls["write"] == 1)

    await h.restart(killed=True)  # the third restart inside the same step
    state = await h.state(run_id)
    assert state["phase"] == "failed"
    assert state["failure"]["code"] == "ENGINE_RESTARTS"
    assert "restarted 3 times" in state["failure"]["message"]
    assert "out of memory" in state["failure"]["message"]
    await h.wait_delivered(run_id)
    assert h.platform.of_type("run.failed")[-1].payload["code"] == "ENGINE_RESTARTS"

    other = h.manager.runs[other_id].store
    assert (await h.state(other_id))["phase"] == "paused"
    assert other.record.restarts == 1  # counted once, never resumed, so never failed
    assert other.valid("collect") is not None  # its finished step is kept


async def test_a_completed_step_resets_the_restart_count(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)

    h.spec = sample_spec(SampleHooks())
    await h.restart(killed=True)
    assert h.manager.runs[run_id].store.record.restarts == 1
    assert (await h.resume(run_id, keys())).status_code == 200
    await h.wait_phase(run_id, "published")
    assert h.manager.runs[run_id].store.record.restarts == 0


async def test_clean_shutdowns_during_one_step_do_not_count_as_restarts(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until(lambda: hooks.calls["write"] == 1)

    for _ in range(MAX_RESTARTS):
        hooks = SampleHooks(block=asyncio.Event())
        h.spec = sample_spec(hooks)
        await h.restart()  # a deploy: shutdown marks the run, startup recovers it
        state = await h.state(run_id)
        assert state["phase"] == "paused" and state["pause_reason"] == "interrupted"
        record = h.manager.runs[run_id].store.record
        assert record.restarts == 0 and record.clean_stop is False
        assert (await h.resume(run_id, keys())).status_code == 200
        await _until(lambda hooks=hooks: hooks.calls["write"] == 1)


async def test_a_record_without_the_restart_field_reads_as_zero(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    path = h.manager.runs[run_id].store.path / "run.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("restarts", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    await h.restart()
    assert h.manager.runs[run_id].store.record.restarts == 0


async def test_finish_during_a_later_step_publishes_the_primary_with_the_gap(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def review(ctx):
        started.set()
        await release.wait()
        ctx.llm("review").complete("review the report")  # the closed budget refuses this call
        return StepResult()

    base = sample_spec()
    spec = replace(base, steps=[*base.steps[:2], Step("review", "Review", Phase.reviewing, review)])
    factory = FakeLLMFactory({"review": ["PASS"]})
    async with EngineHarness(spec, tmp_path / "runs", client_factory=factory) as h:
        run_id = await h.create("auto")
        async with asyncio.timeout(5):
            await started.wait()  # `write` already wrote the primary output
        gap = "This stage reached its time limit of 60 minutes, so it ended on what it had."
        asked = await h.post(ENGINE_RUN_FINISH, run_id, {"gap": gap})
        assert asked.status_code == 200
        release.set()
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)

        primary = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
        assert len(primary) == 1
        meta, content = primary[0]
        assert content == b"ok [narrow]"
        assert meta.metadata["review_complete"] is False
        assert meta.metadata["gaps"] == [gap]
        assert h.manager.runs[run_id].store.record.incomplete is True
        ended = await h.post(ENGINE_RUN_FINISH, run_id, {"gap": gap})
        assert ended.status_code == 409 and ended.json()["code"] == "RUN_CLOSED"
        unknown = await h.post(ENGINE_RUN_FINISH, "run-unknown", {"gap": gap})
        assert unknown.status_code == 404
