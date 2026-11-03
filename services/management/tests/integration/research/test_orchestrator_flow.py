import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.core.errors import APIError
from management.research.orchestrator import accept_stage, apply_engine_event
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


async def test_schema_mismatch_rejected(pipeline):
    harness, db, run, stage, _ = pipeline
    await publish(db, run, stage, schema="other.output/v1")
    with pytest.raises(APIError) as info:
        await accept_stage(
            db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
        )
    assert info.value.code == "SCHEMA_MISMATCH"
    assert stage.status == "COMPLETED"


def _require(harness, fakes, schemas):
    """The next engine declares these inputs as required (the client caches capabilities)."""
    fakes["experiment_design"].capabilities.required_input_schemas = schemas
    harness.app.state.engines.get("experiment_design")._capabilities = None


async def test_accept_names_a_required_input_the_stage_did_not_produce(pipeline):
    harness, db, run, stage, fakes = pipeline
    _require(harness, fakes, ["experiment_design.lock/v1"])
    await publish(db, run, stage)
    with pytest.raises(APIError) as info:
        await accept_stage(
            db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
        )
    assert info.value.code == "NEXT_STAGE_INPUT_MISSING"
    assert "experiment_design.lock/v1" in info.value.message
    assert "Send this stage back" in info.value.message
    assert stage.status == "COMPLETED"  # the stage stays open: the researcher can send it back


async def test_accept_goes_on_when_the_stage_produced_the_required_input(pipeline):
    harness, db, run, stage, fakes = pipeline
    _require(harness, fakes, ["hypothesis.hypotheses/v2"])
    await publish(db, run, stage)
    await accept_stage(
        db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
    )
    assert stage.status == "ACCEPTED"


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


async def test_stage_decisions_and_run_endings_reach_the_audit_log(pipeline):
    harness, db, run, stage, _ = pipeline
    await publish(db, run, stage)
    await accept_stage(
        db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
    )
    await db.flush()
    rows = (
        await db.scalars(
            select(AuditEvent)
            .where(AuditEvent.resource_id == str(run.id))
            .order_by(AuditEvent.created_at)
        )
    ).all()
    decided = [row for row in rows if row.action == "run.decision_recorded"]
    assert [row.details["decision"] for row in decided] == ["accept"]
    assert decided[0].project_id == run.project_id
    # Waiting for review is not an ending: only the decision is recorded.
    assert not [row for row in rows if row.action == "run.status_changed"]


async def test_a_failed_stage_records_the_run_ending(pipeline):
    _, db, run, stage, _ = pipeline
    await apply_engine_event(
        db, stage, lifecycle("run.failed", phase="failed", payload={"code": "x", "message": "m"})
    )
    await db.flush()
    ending = await db.scalar(
        select(AuditEvent).where(
            AuditEvent.resource_id == str(run.id), AuditEvent.action == "run.status_changed"
        )
    )
    assert ending.details["after"] == "failed" and ending.actor_user_id is None
