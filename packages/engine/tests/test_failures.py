from logos_contract import Phase

from logos_engine import EngineSpec, Step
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
