"""Review fixes of the runtime: a run is never left without a runner, and the prior run is read
safely, once and off the event loop."""

import asyncio
import json
import threading
from collections import Counter

from logos_contract import CONTRACT_VERSION, PauseReason, Phase, RunCreateRequest, RunResumeRequest

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.context import PriorRun
from logos_engine.runner import set_phase
from logos_engine.store import RunRecord, RunStore, StepManifest, open_prior
from logos_engine.testing import EngineHarness, SampleHooks
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys

KEYS = ["s1", "s2", "s3", "s4"]


async def _gate_open_after_a_restart(make):
    h = await make()
    run_id = await h.create("light")
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    await h.restart()
    return h, run_id, gate


async def _until_write_runs(hooks):
    pause = Backoff()
    async with asyncio.timeout(5):
        while hooks.calls["write"] < 1:
            await pause()


# -- a run stuck with nothing running it ------------------------------------------------------


async def test_a_gate_answered_after_a_restart_stays_resumable(make):
    h = await make()
    run_id = await h.create("light")
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    await h.wait_delivered(run_id)
    before = len(h.platform.events)
    await h.restart()  # no keys in memory
    state = await h.state(run_id)
    assert state["phase"] == "awaiting_researcher"
    assert state["open_gate"]["gate_id"] == gate["gate_id"]
    early = await h.resume(run_id, keys())  # the gate is still open: the run is not paused
    assert early.status_code == 409 and early.json()["code"] == "RUN_NOT_PAUSED"
    answered = await h.answer(run_id, gate["gate_id"])
    assert answered.json()["phase"] == "paused" and answered.json()["pause_reason"] == "interrupted"
    await h.wait_delivered(run_id)
    # The order the Platform relies on; it leaves `awaiting_review` at the gate's close
    new = h.platform.events[before:]
    assert new[0].type == "run.gate_closed"
    last = [e for e in new if e.type == "run.phase_changed"][-1]
    assert last.payload["reason"] == "interrupted" and new.index(last) > 0
    resumed = await h.resume(run_id, keys())
    assert resumed.status_code == 200
    await h.wait_phase(run_id, "published")


async def test_an_answered_gate_with_keys_in_memory_starts_a_runner(make):
    h, run_id, gate = await _gate_open_after_a_restart(make)
    resume = RunResumeRequest.model_validate(keys())
    h.manager.runs[run_id].secrets = h.manager._secrets_of(resume.models, resume.integrations)
    assert (await h.answer(run_id, gate["gate_id"])).status_code == 200
    await h.wait_phase(run_id, "published")


async def _paused_with_a_stuck_runner(make, release: asyncio.Event, delay: float):
    """A paused run whose old runner needs up to ``delay`` seconds after the cancel to end."""
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until_write_runs(hooks)
    handle = h.manager.runs[run_id]
    handle.task.cancel()
    await asyncio.wait({handle.task})
    hooks.block = None

    async def stuck():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            with_timeout = asyncio.timeout(delay)
            try:
                async with with_timeout:
                    await release.wait()  # still winding down
            except TimeoutError:
                pass

    handle.task = asyncio.get_running_loop().create_task(stuck())
    await asyncio.sleep(0)
    set_phase(handle.store, Phase.paused, PauseReason.researcher)
    return h, run_id


async def test_resume_waits_for_the_old_runner_to_stop(make):
    h, run_id = await _paused_with_a_stuck_runner(make, asyncio.Event(), delay=0.3)
    h.manager._stop_seconds = 3.0
    # The settle time (0.05 s) is far shorter than the wind-down: resume still starts a runner.
    resumed = await h.resume(run_id)
    assert resumed.status_code == 200
    await h.wait_phase(run_id, "published")


async def test_resume_answers_a_retryable_error_while_the_old_runner_still_runs(make):
    release = asyncio.Event()
    h, run_id = await _paused_with_a_stuck_runner(make, release, delay=30)
    h.manager._stop_seconds = 0.1
    refused = await h.resume(run_id)
    assert refused.status_code == 503 and refused.json()["code"] == "RUN_STOPPING"
    assert (await h.state(run_id))["phase"] == "paused"  # not left active without a runner
    release.set()
    await asyncio.sleep(0.05)
    assert (await h.resume(run_id)).status_code == 200
    await h.wait_phase(run_id, "published")


async def test_resume_sets_no_keys_on_a_run_that_is_not_paused(make):
    h, run_id, _ = await _gate_open_after_a_restart(make)
    refused = await h.resume(run_id, keys())
    assert refused.status_code == 409
    assert h.manager.runs[run_id].secrets is None


async def test_resume_of_a_running_run_keeps_its_keys(make):
    hooks = SampleHooks(block=asyncio.Event())
    h = await make(hooks=hooks)
    run_id = await h.create("auto")
    await _until_write_runs(hooks)
    handle = h.manager.runs[run_id]
    before = handle.secrets
    assert (await h.resume(run_id, keys())).status_code == 200  # already running
    assert handle.secrets is before
    hooks.block.set()
    await h.wait_phase(run_id, "published")


# -- the prior run ----------------------------------------------------------------------------


def _request(stage_run_id: str, prior: str | None = None) -> RunCreateRequest:
    inputs = {"prior_engine_run_id": prior} if prior else {}
    return RunCreateRequest.model_validate(
        {
            "contract_version": CONTRACT_VERSION,
            "platform_run_id": "p",
            "stage_run_id": stage_run_id,
            "stage_key": "x",
            "interaction_mode": "auto",
            "token_budget": 1000,
            "callback_url": "http://p/cb",
            "inputs": inputs,
            **keys(),
        }
    )


def _finished_prior(root, steps, phase=Phase.published):
    record = RunRecord(engine_run_id="run-prior", stage_run_id="sp", mode="auto", phase=phase)
    prior = RunStore.create(root, _request("sp"), record, steps)
    out = prior.write_output("s1", "s1.txt", "hello")
    prior.write_manifest(StepManifest(step="s1", attempt=1, outputs={"s1.txt": out}))
    prior.append_event("run.phase_changed", payload={"from": None}, phase=phase)
    return prior


def _current(root, steps):
    record = RunRecord(engine_run_id="run-now", stage_run_id="sn", mode="auto")
    return RunStore.create(root, _request("sn", "run-prior"), record, steps)


def test_the_prior_run_is_opened_with_its_own_step_list(tmp_path):
    _finished_prior(tmp_path, KEYS)
    store = _current(tmp_path, ["s0", *KEYS])  # a step was added since the prior run
    prior = open_prior(store)
    assert prior is not None and prior.step_keys == KEYS
    assert PriorRun(prior).read_text("s1", "s1.txt") == "hello"


def test_a_prior_run_that_cannot_be_read_is_none_not_an_error(tmp_path):
    prior = _finished_prior(tmp_path, KEYS)
    store = _current(tmp_path, KEYS)
    (prior.path / "run.json").write_text("{not json")
    assert open_prior(store) is None
    (prior.path / "run.json").unlink()
    assert open_prior(store) is None


def test_a_prior_run_without_a_recorded_step_list_is_not_trusted(tmp_path):
    prior = _finished_prior(tmp_path, KEYS)
    store = _current(tmp_path, KEYS)
    data = json.loads((prior.path / "run.json").read_text())
    del data["step_keys"]
    (prior.path / "run.json").write_text(json.dumps(data))
    assert open_prior(store) is None


def test_a_prior_run_that_has_not_finished_is_not_used(tmp_path):
    _finished_prior(tmp_path, KEYS, phase=Phase.drafting)
    heard: list[str] = []
    assert open_prior(_current(tmp_path, KEYS), on_unfinished=heard.append) is None
    assert heard == ["run-prior"]


def test_each_step_of_the_prior_run_is_validated_once(tmp_path, monkeypatch):
    _finished_prior(tmp_path, KEYS)
    prior = open_prior(_current(tmp_path, KEYS))
    calls: Counter = Counter()
    real = RunStore.valid

    def counting(self, step_key):
        calls[step_key] += 1
        return real(self, step_key)

    monkeypatch.setattr(RunStore, "valid", counting)
    reader = PriorRun(prior)
    for _ in range(3):
        assert reader.exists("s1", "s1.txt")
        assert reader.read_text("s1", "s1.txt") == "hello"
    assert calls == {"s1": 1}


def test_opening_the_prior_run_does_not_parse_its_events(tmp_path, monkeypatch):
    _finished_prior(tmp_path, KEYS)
    store = _current(tmp_path, KEYS)
    reads: Counter = Counter()
    real = RunStore.events

    def counting(self, after, limit):
        reads[self.path.name] += 1
        return real(self, after, limit)

    monkeypatch.setattr(RunStore, "events", counting)
    prior = open_prior(store)
    PriorRun(prior)
    assert reads["run-prior"] == 0
    assert prior.last_seq == 1 and reads["run-prior"] == 1  # read on first use, once
    assert prior.last_seq == 1 and reads["run-prior"] == 1
    assert prior.append_event("run.cost", phase=Phase.published).source_seq == 2


# -- the prior run in a revision --------------------------------------------------------------


def _spec(seen: list, *, first_step: bool = False) -> EngineSpec:
    def make(key: str, previous: str | None):
        def run(ctx):
            if previous is not None:
                ctx.read_text(previous, f"{previous}.txt")
            revision = ctx.revision
            if revision is not None and key == "s3":
                prior = revision.prior
                found = prior is not None and prior.exists("s4", "s4.json")
                seen.append(prior.read_json("s4", "s4.json") if found else None)
            outputs = {f"{key}.txt": f"{key} output"}
            if key == "s4":
                outputs |= {"s4.json": {"from": "s4"}, "out.md": "done"}
            return StepResult(outputs=outputs)

        return run

    steps = [
        Step(k, k, Phase.drafting, make(k, KEYS[i - 1] if i else None)) for i, k in enumerate(KEYS)
    ]
    if first_step:  # a step added in front of the others since the prior run
        steps.insert(0, Step("s0", "s0", Phase.drafting, lambda ctx: StepResult(outputs={})))
    return EngineSpec(
        engine_key="boom",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={
            "out.md": "boom.out/v1",
            "s4.json": "boom.s4json/v1",
            **{f"{k}.txt": f"boom.{k}/v1" for k in KEYS},
        },
        reuses_prior_run=True,
        revise_entry="s3",
    )


def _revision(prior: str) -> dict:
    feedback = [{"source_stage_key": "x", "note": "n", "findings": []}]
    return {"inputs": {"prior_engine_run_id": prior, "revision": True, "feedback": feedback}}


async def test_a_revision_reads_the_prior_run_even_after_the_step_list_changed(tmp_path):
    seen: list = []
    async with EngineHarness(_spec(seen), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "published")
        later = _spec(seen, first_step=True)
        h.spec = later
        await h.restart()
        second = await h.create("auto", stage_run_id="sr-2", **_revision(first))
        await h.wait_phase(second, "published")
    assert seen[-1] == {"from": "s4"}


async def test_a_revision_of_a_prior_run_that_is_still_running_reuses_and_reads_nothing(tmp_path):
    seen: list = []
    async with EngineHarness(_spec(seen), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "published")
        h.manager.runs[first].store.update(phase=Phase.drafting)  # as if it were still running
        second = await h.create("auto", stage_run_id="sr-2", **_revision(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
    skipped = [e for e in events if e["type"] == "boom.run_not_reused"]
    assert len(skipped) == 1 and skipped[0]["payload"]["reason"] == "prior_running"
    assert [e for e in events if e["type"] == "boom.run_revising"] == []
    assert seen[-1] is None


# -- copies off the event loop ----------------------------------------------------------------


async def test_the_copy_of_a_prior_run_does_not_block_the_event_loop(tmp_path):
    entered, release = threading.Event(), threading.Event()
    threads: list[int] = []

    def hook(*_):
        threads.append(threading.get_ident())
        entered.set()
        release.wait(2)

    spec = _spec([])
    spec.reuse_prior = hook
    async with EngineHarness(spec, tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "published")
        body = {"stage_run_id": "sr-2", **_revision(first)}
        pending = asyncio.create_task(h.create("auto", **body))
        again = asyncio.create_task(h.create("auto", **body))
        await asyncio.to_thread(entered.wait, 2)
        health = await h.client.get("/health")  # answered while the copy is running
        assert health.status_code == 200 and not release.is_set()
        release.set()
        second, duplicate = await pending, await again
        await h.wait_phase(second, "published")
    assert second == duplicate
    assert len(threads) == 1 and threads[0] != threading.get_ident()
