from uuid import uuid4

import pytest

from management.core.errors import APIError
from management.research.models import RunArtifact
from management.research.orchestrator import accept_stage, apply_engine_event
from tests.helpers.research import lifecycle, open_pipeline


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


async def publish(db, run, stage, schema="hypothesis.hypotheses/v1"):
    artifact = RunArtifact(
        id=uuid4(),
        run_id=run.id,
        stage_run_id=stage.id,
        schema_id=schema,
        version=1,
        is_primary=True,
        kind="other",
        filename="result.json",
        content_type="application/json",
        storage_key=uuid4().hex,
        size_bytes=2,
        sha256="0" * 64,
    )
    db.add(artifact)
    await db.flush()
    await apply_engine_event(
        db,
        stage,
        lifecycle("run.published", phase="published", payload={"artifact_id": str(artifact.id)}),
    )
    return artifact


async def test_start_creates_first_stage_with_request(pipeline):
    _, _, run, stage, fakes = pipeline
    req = fakes["hypothesis"].requests[0]
    assert stage.status == "RUNNING" and req.stage_key == "hypothesis"
    assert req.models.stage.identity != req.models.review.identity
    assert req.inputs.params == {"topic": run.topic, "domains": ["ml"]}
    assert req.inputs.prior_engine_run_id is None
    assert "model-test-secret" not in str(stage.config_snapshot)


async def test_schema_mismatch_rejected(pipeline):
    harness, db, run, stage, _ = pipeline
    await publish(db, run, stage, schema="other.output/v1")
    with pytest.raises(APIError) as info:
        await accept_stage(
            db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
        )
    assert info.value.code == "SCHEMA_MISMATCH"
    assert stage.status == "COMPLETED"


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
