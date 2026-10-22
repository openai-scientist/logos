import asyncio

import pytest
from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepError, StepResult, runner
from logos_engine.provider import ProviderUnavailable
from logos_engine.runner import MAX_PROVIDER_PAUSES, PROVIDER_WAITS
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in PROVIDER_WAITS))


def test_waits_ride_out_a_long_outage():
    """Live: an ag/ backend returned 503 for 30+ minutes; the Platform resumes at once."""
    assert sum(PROVIDER_WAITS) >= 25 * 60 and list(PROVIDER_WAITS) == sorted(PROVIDER_WAITS)
    assert MAX_PROVIDER_PAUSES == len(PROVIDER_WAITS) + 1


def _spec(*runs, retryable=False):
    steps = [
        Step(f"s{i}", f"S{i}", Phase.drafting, run, retryable=retryable)
        for i, run in enumerate(runs)
    ]
    return EngineSpec(
        engine_key="pp",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={"out.md": "pp.out/v1"},
        activity_types=["pp.provider_unavailable", "pp.step_retry"],
    )


async def _paused_times(h, run_id, n):
    """Until the run is paused for the n-th time by the provider."""
    async with asyncio.timeout(5):
        while True:
            state = await h.state(run_id)
            seen = [e for e in await h.events(run_id) if e["type"] == "pp.provider_unavailable"]
            if state["phase"] == "paused" and len(seen) == n:
                return
            await asyncio.sleep(0.01)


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


async def test_counter_resets_after_a_step_completes(tmp_path):
    first, second = [], []

    def flaky(calls):
        def run(ctx):
            calls.append(1)
            if len(calls) <= MAX_PROVIDER_PAUSES - 1:
                raise ProviderUnavailable("down")
            return StepResult(outputs={"out.md": "done"})

        return run

    spec = _spec(flaky(first), flaky(second))
    async with EngineHarness(spec, tmp_path / "runs") as h:
        run_id = await h.create("auto")
        # MAX-1 pauses on s0, then s0 completes, then MAX-1 pauses on s1: never reaches MAX
        for n in range(1, 2 * (MAX_PROVIDER_PAUSES - 1) + 1):
            await _paused_times(h, run_id, n)
            await h.resume(run_id, keys())
        state = await h.wait_phase(run_id, "published")
    assert state["failure"] is None
    assert len(first) == MAX_PROVIDER_PAUSES and len(second) == MAX_PROVIDER_PAUSES


async def test_wrapped_provider_unavailable_also_pauses(tmp_path):
    def run(ctx):
        try:
            raise ProviderUnavailable("down")
        except ProviderUnavailable as exc:
            raise StepError("WRAPPED", "agent failed") from exc

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "paused")
    assert state["pause_reason"] == "interrupted"


async def test_retryable_step_is_not_retried_on_provider_unavailable(tmp_path):
    calls = []
    async with EngineHarness(_spec(_down(calls), retryable=True), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "paused")
        assert not h.platform.of_type("pp.step_retry")
    assert len(calls) == 1


async def test_another_service_outage_also_pauses(tmp_path):
    """Live: Semantic Scholar rate-limited every query and screening failed the stage."""
    from logos_engine import ServiceUnavailable

    def sources_down(ctx):
        raise ServiceUnavailable("all literature sources rate limited")

    async with EngineHarness(_spec(sources_down), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "paused")
        assert state["pause_reason"] == "interrupted"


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


async def test_rerun_from_runs_the_earlier_step_again(tmp_path):
    """Live: screening read the search's record of a rate-limited source; resuming only the
    screen saw the same record every time. The resume must search again."""
    from logos_engine import ServiceUnavailable

    searches, screens = [], []

    def search(ctx):
        searches.append(1)
        return StepResult(outputs={"hits.md": f"search {len(searches)}"})

    def screen(ctx):
        screens.append(1)
        if len(searches) == 1:
            raise ServiceUnavailable("source rate limited", rerun_from="s0")
        return StepResult(outputs={"out.md": "done"})

    spec = _spec(search, screen)
    async with EngineHarness(spec, tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "paused")
        await h.resume(run_id)
        await h.wait_phase(run_id, "published")
    assert (len(searches), len(screens)) == (2, 2)


async def test_an_earlier_step_completing_does_not_reset_the_pause_count(tmp_path):
    from logos_engine import ServiceUnavailable

    searches = []

    def search(ctx):
        searches.append(1)
        return StepResult(outputs={"hits.md": "x"})

    def screen(ctx):
        raise ServiceUnavailable("still down", rerun_from="s0")

    async with EngineHarness(_spec(search, screen), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        for n in range(1, MAX_PROVIDER_PAUSES):
            await _paused_times(h, run_id, n)
            await h.resume(run_id)
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "PROVIDER_UNAVAILABLE"
    assert len(searches) == MAX_PROVIDER_PAUSES
