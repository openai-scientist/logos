"""Restart, pause, cancel, outbox and the service key."""

import asyncio
from collections import Counter
from dataclasses import replace

import pytest
from logos_contract import Phase
from logos_contract.paths import ENGINE_RUN_FINISH

from logos_engine.provider import ProviderUnavailable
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


async def test_a_tool_reads_the_run_and_an_engine_without_it_answers_404(tmp_path):
    from dataclasses import replace

    from logos_engine.testing import EngineHarness, FakeLLMFactory

    def notes(ctx, body):
        scope = (
            ctx.read_json("collect", "notes.json")["scope"]
            if ctx.exists("collect", "notes.json")
            else None
        )
        return {"scope": scope, "asked": body.get("q")}

    spec = replace(sample_spec(SampleHooks()), tools={"notes": notes})
    h = await EngineHarness(
        spec, tmp_path / "runs", client_factory=FakeLLMFactory({"review": ["PASS"]})
    ).start()
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        answer = await h.client.post(
            f"/runs/{run_id}/tools/notes", json={"q": "x"}, headers=h.headers
        )
        assert answer.status_code == 200 and answer.json() == {"scope": "narrow", "asked": "x"}
        unknown = await h.client.post(f"/runs/{run_id}/tools/nope", json={}, headers=h.headers)
        assert unknown.status_code == 404 and unknown.json()["code"] == "TOOL_NOT_FOUND"
        keyless = await h.client.post(f"/runs/{run_id}/tools/notes", json={})
        assert keyless.status_code == 401
        missing = await h.client.post("/runs/run-unknown/tools/notes", json={}, headers=h.headers)
        assert missing.status_code == 404 and missing.json()["code"] == "RUN_NOT_FOUND"
    finally:
        await h.stop()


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


@pytest.mark.parametrize("provider_down", [False, True])
async def test_finish_during_a_later_step_publishes_the_primary_with_the_gap(
    tmp_path, provider_down
):
    started, release = asyncio.Event(), asyncio.Event()

    async def review(ctx):
        started.set()
        await release.wait()
        if provider_down:  # once asked to end, a failed call is no outage to wait out
            raise ProviderUnavailable("model request failed")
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
