import asyncio

import pytest
from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult, runner
from logos_engine.provider import ProviderUnavailable
from logos_engine.runner import MAX_PROVIDER_PAUSES, PROVIDER_WAITS
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in PROVIDER_WAITS))


def _spec(*runs):
    steps = [Step(f"s{i}", f"S{i}", Phase.drafting, run) for i, run in enumerate(runs)]
    return EngineSpec(
        engine_key="pp",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={"out.md": "pp.out/v1"},
        activity_types=["pp.provider_unavailable"],
    )


async def _paused_times(h, run_id, n):
    """Until the run is paused for the n-th time by the provider."""
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            state = await h.state(run_id)
            seen = [e for e in await h.events(run_id) if e["type"] == "pp.provider_unavailable"]
            if state["phase"] == "paused" and len(seen) == n:
                return
            await pause()


def _down(calls):
    def run(ctx):
        calls.append(1)
        raise ProviderUnavailable("503 outlasted the retries")

    return run


async def test_provider_unavailable_pauses_interrupted(tmp_path):
    calls = []
    async with EngineHarness(_spec(_down(calls)), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "paused")
        await h.wait_delivered(run_id)
        assert state["pause_reason"] == "interrupted"
        event = h.platform.of_type("pp.provider_unavailable")[-1]
        assert event.payload == {"step": "s0", "pauses": 1, "rerun_from": None}
        reasons = [e.payload.get("reason") for e in h.platform.of_type("run.phase_changed")]
        assert reasons[-1] == "interrupted"
    assert len(calls) == 1


async def test_resume_after_provider_pause_runs_the_step_again(tmp_path):
    calls = []

    def flaky(ctx):
        calls.append(1)
        if len(calls) == 1:
            raise ProviderUnavailable("down")
        return StepResult(outputs={"out.md": "done"})

    async with EngineHarness(_spec(flaky), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "paused")
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
    assert len(calls) == 2


async def test_third_consecutive_pause_fails_provider_unavailable(tmp_path):
    calls = []
    async with EngineHarness(_spec(_down(calls)), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        for n in range(1, MAX_PROVIDER_PAUSES):
            await _paused_times(h, run_id, n)
            assert (await h.resume(run_id, keys())).status_code == 200
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "PROVIDER_UNAVAILABLE"
    assert len(calls) == MAX_PROVIDER_PAUSES


async def test_a_wait_the_provider_named_is_no_failed_try(tmp_path, monkeypatch):
    """COIL run 1a157f9b (24 December 2026): the account said it opened again in 22 minutes; the
    engine guessed seven waits, failed the run, and the rerun began from the first step."""
    monkeypatch.setattr(runner, "REOPEN_MARGIN", 0.0)
    calls = []

    def closed(ctx):
        calls.append(1)
        if len(calls) <= MAX_PROVIDER_PAUSES + 2:
            raise ProviderUnavailable("closed", opens_in=0.01)
        return StepResult(outputs={"out.md": "done"})

    async with EngineHarness(_spec(closed), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        for n in range(1, MAX_PROVIDER_PAUSES + 3):
            await _paused_times(h, run_id, n)
            assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        event = h.platform.of_type("pp.provider_unavailable")[-1]
    assert event.payload == {"step": "s0", "pauses": 0, "rerun_from": None, "opens_in": 0.01}


async def test_named_waits_past_their_limit_count_as_failed_tries(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MAX_NAMED_WAIT", 0.0)
    calls = []

    def closed(ctx):
        calls.append(1)
        raise ProviderUnavailable("closed", opens_in=600)

    async with EngineHarness(_spec(closed), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        for n in range(1, MAX_PROVIDER_PAUSES):
            await _paused_times(h, run_id, n)
            assert (await h.resume(run_id, keys())).status_code == 200
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "PROVIDER_UNAVAILABLE"


async def test_usage_is_reported_within_a_long_step(tmp_path):
    """Live: the PI and a stage spent the same tokens at once; the Platform saw the stage's
    spending only at step ends, too late to pause the run."""

    def spend(ctx):
        for _ in range(3):
            ctx.usage.add("stage", runner.USAGE_REPORT_TOKENS, 0)
        return StepResult(outputs={"out.md": "done"})

    async with EngineHarness(_spec(spend), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        totals = [
            sum(c["input_tokens"] + c["output_tokens"] for c in e.payload["usage"].values())
            for e in h.platform.of_type("run.cost")
        ]
        assert totals[:3] == [10_000, 20_000, 30_000]
