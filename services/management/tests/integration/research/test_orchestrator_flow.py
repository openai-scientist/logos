
import pytest
from sqlalchemy import select

from management.research.models import StageRun
from management.research.orchestrator import (
    accept_stage,
    apply_engine_event,
)
from tests.helpers.research import lifecycle, open_pipeline, publish


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


async def test_start_creates_first_stage_with_request(pipeline):
    _, _, run, stage, fakes = pipeline
    req = fakes["hypothesis"].requests[0]
    assert stage.status == "RUNNING" and req.stage_key == "hypothesis"
    assert req.models.stage.identity != req.models.review.identity
    assert req.inputs.params == {"case": run.research_case}  # the only aim the stage gets
    assert req.inputs.params["case"]["status"] == "settled"
    assert req.inputs.params["case"]["problem"]["text"] == "Compare two retrieval methods"
    assert stage.config_snapshot["inputs"]["params"]["case"] == run.research_case
    assert req.inputs.prior_engine_run_id is None
    assert "model-test-secret" not in str(stage.config_snapshot)


CARD = "hypothesis.evidence/v1"


async def test_failed_event_marks_failed(pipeline):
    _, db, run, stage, _ = pipeline
    await apply_engine_event(
        db,
        stage,
        lifecycle(
            "run.failed",
            phase="failed",
            payload={"code": "engine_restarted", "message": "Restarted"},
        ),
    )
    assert stage.status == "FAILED" and run.status == "failed"
    assert stage.failure["code"] == "engine_restarted"
    assert run.failure_message == "Restarted"


async def test_usage_events_are_totals_and_do_not_double_count(pipeline):
    _, db, run, stage, _ = pipeline
    for tokens in (250, 500):
        await apply_engine_event(
            db,
            stage,
            lifecycle("run.cost", payload={"usage": {"stage": {"input_tokens": tokens}}}),
        )
    assert stage.tokens_used == 500 and run.tokens_used == 500


async def test_usage_sums_input_and_output_of_every_role(pipeline):
    _, db, run, stage, _ = pipeline
    event = lifecycle(
        "run.cost",
        payload={
            "usage": {
                "stage": {"input_tokens": 1000, "output_tokens": 200, "cached_tokens": 800},
                "review": {"input_tokens": 300, "output_tokens": 50},
            }
        },
    )
    await apply_engine_event(db, stage, event)
    assert stage.tokens_used == 1550  # cached input is part of input, not added again
    assert stage.config_snapshot["usage"]["review"] == {"input": 300, "output": 50}


async def accept_first_stage_with_spend(pipeline, *, spent):
    harness, db, run, stage, fakes = pipeline
    await publish(db, run, stage)
    run.tokens_used = spent
    await accept_stage(
        db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
    )
    return run, fakes


async def test_stage_gets_the_remaining_tokens(pipeline):
    run, fakes = await accept_first_stage_with_spend(pipeline, spent=1_500_000)
    requests = [r for fake in fakes.values() for r in fake.requests]
    assert run.status != "budget_exceeded"
    assert len(requests) == 2
    assert requests[0].token_budget == 4_000_000
    assert requests[-1].token_budget == run.token_budget - 1_500_000 == 2_500_000


async def test_a_spent_budget_stops_before_the_next_stage(pipeline):
    run, fakes = await accept_first_stage_with_spend(pipeline, spent=4_000_000)
    assert run.status == "budget_exceeded"
    assert sum(len(fake.requests) for fake in fakes.values()) == 1


async def test_stage_run_pins_the_input_artifacts_it_was_handed(pipeline):
    harness, db, run, stage, fakes = pipeline
    artifact = await publish(db, run, stage)
    await accept_stage(
        db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
    )
    sent = next(r for fake in fakes.values() for r in fake.requests if r.stage_key != "hypothesis")
    pinned = {m["artifact_id"]: m for m in sent.inputs.model_dump(by_alias=True)["artifacts"]}
    second = await db.scalar(
        select(StageRun).where(
            StageRun.research_run_id == run.id, StageRun.stage_key == sent.stage_key
        )
    )
    manifest = {m["artifact_id"]: m for m in second.config_snapshot["input_manifest"]}
    assert str(artifact.id) in manifest
    assert manifest[str(artifact.id)]["sha256"] == artifact.sha256
    assert manifest[str(artifact.id)]["version"] == artifact.version
    assert manifest.keys() == pinned.keys()
