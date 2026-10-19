from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import MODEL_KEY


def _spec(run, *, retryable=False):
    return EngineSpec(
        engine_key="boom",
        version="1",
        steps=[Step("only", "Only", Phase.drafting, run, retryable=retryable)],
        primary_artifact="out.md",
        output_schemas={"out.md": "boom.out/v1"},
        activity_types=["boom.step_retry"],
    )


async def test_step_failure_ends_the_run_failed_and_hides_keys(tmp_path):
    def run(ctx):
        raise RuntimeError(f"upstream said {MODEL_KEY}")

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
        await h.wait_delivered(run_id)
        assert h.platform.types()[-1] == "run.failed"
    assert state["failure"]["code"] == "STEP_FAILED"
    assert MODEL_KEY not in state["failure"]["message"] and "***" in state["failure"]["message"]


async def test_retryable_step_gets_exactly_one_more_try(tmp_path):
    calls = []

    def flaky(ctx):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return StepResult(outputs={"out.md": "done"})

    async with EngineHarness(_spec(flaky, retryable=True), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    assert len(calls) == 2

    calls.clear()

    def always(ctx):
        calls.append(1)
        raise RuntimeError("down")

    async with EngineHarness(_spec(always, retryable=True), tmp_path / "runs2") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "failed")
    assert len(calls) == 2


async def test_undeclared_next_step_fails_the_run(tmp_path):
    spec = _spec(lambda ctx: StepResult(outputs={"out.md": "x"}, next="only"))
    async with EngineHarness(spec, tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "INVALID_EDGE"


async def test_missing_primary_artifact_fails_the_run(tmp_path):
    async with EngineHarness(_spec(lambda ctx: StepResult()), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "PRIMARY_ARTIFACT_MISSING"
