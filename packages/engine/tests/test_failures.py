from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.context import StepError
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import MODEL_KEY


def _spec(run):
    return EngineSpec(
        engine_key="boom",
        version="1",
        steps=[Step("only", "Only", Phase.drafting, run)],
        primary_artifact="out.md",
        output_schemas={"out.md": "boom.out/v1"},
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


async def test_empty_step_error_code_is_recorded_as_a_failure(tmp_path):
    def run(ctx):
        raise StepError("", "the local computation failed")

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
        await h.wait_delivered(run_id)

    assert state["failure"]["code"] == "STEP_FAILED"
    assert state["failure"]["message"]
    assert h.platform.types()[-1] == "run.failed"
