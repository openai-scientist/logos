from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from logos_contract import FAILURE_ENGINE_RUN_LOST

from management.research import healing

pytestmark = pytest.mark.unit


def _stage(code="ENGINE_ERROR", *, message="", step_key="fit"):
    return SimpleNamespace(
        failure={"code": code, "message": message},
        step_key=step_key,
        stage_key="hypothesis",
        status="FAILED",
        prior_stage_run_id=None,
        origin_decision_id=None,
    )


class _Db:
    def __init__(self, values=None):
        self.values = values or {}

    async def get(self, model, key):
        return self.values.get(key)


def test_failure_classification_distinguishes_attention_input_and_repeat_defects():
    assert healing.failure_code(SimpleNamespace(failure=None)) == "UNKNOWN"
    assert healing.classify(_stage(healing.FAILURE_ABANDONED), None) == "needs_you"
    assert healing.classify(_stage("NOT_TRANSIENT"), None) == "defect"
    assert (
        healing.classify(_stage("PLATFORM_ERROR", message=healing.DOWNLOAD_MISSING), None)
        == "defect"
    )
    previous = _stage("ENGINE_ERROR", step_key="fit")
    assert healing.classify(_stage("ENGINE_ERROR", step_key="fit"), previous) == "defect"
    assert healing.classify(_stage(FAILURE_ENGINE_RUN_LOST), None) == "transient"
    assert healing.classify(_stage("ENGINE_ERROR", step_key="other"), previous) == "transient"


def test_input_problem_and_failure_reason_cover_the_researcher_facing_cases():
    missing = _stage("INVALID_PARAMS", message="The run needs a plan as an input (plan/v1)")
    assert healing._input_problem(missing) == ("missing_input", "plan/v1")
    assert healing._input_problem(_stage("PLATFORM_ERROR", message=healing.DOWNLOAD_MISSING)) == (
        "artifact_404",
        None,
    )
    assert healing._input_problem(_stage("ENGINE_ERROR")) is None

    blocked = _stage(healing.FAILURE_ENGINE_RUN_LOST)
    blocked.failure["heal_blocked"] = {"message": "engine is offline"}
    assert "engine is offline" in healing._failed_reason(blocked, "transient", 1)
    assert healing._failed_reason(_stage(healing.FAILURE_ABANDONED), "needs_you", 0).startswith(
        "A project manager abandoned"
    )
    assert (
        healing._failed_reason(
            _stage(healing.FAILURE_STAGE_INPUT_MISSING, message="send it back"), "defect", 0
        )
        == "send it back"
    )
    assert (
        healing._failed_reason(
            _stage(healing.FAILURE_STAGE_TIME_LIMIT, message="time limit"), "defect", 0
        )
        == "time limit"
    )
    assert "did not try again" in healing._failed_reason(
        _stage(FAILURE_ENGINE_RUN_LOST), "transient", 0
    )
    assert "used all 2" in healing._failed_reason(_stage(FAILURE_ENGINE_RUN_LOST), "transient", 2)
    assert "not a temporary problem" in healing._failed_reason(_stage("BROKEN"), "defect", 0)
    assert "Fix the cause" in healing._failed_reason(_stage("BROKEN"), "needs_you", 0)


def test_heal_chain_counts_only_system_reruns_and_normalizes_datetimes():
    first = SimpleNamespace(origin_decision_id="d1", prior_stage_run_id=None)
    current = SimpleNamespace(origin_decision_id="d2", prior_stage_run_id="s1")
    db = _Db(
        {
            "d2": SimpleNamespace(action="rerun", actor="system"),
            "d1": SimpleNamespace(action="stop", actor="user"),
            "s1": first,
        }
    )
    assert __import__("asyncio").run(healing.heals_used(db, current)) == 1
    naive = datetime(2026, 12, 5, 10, 0)
    aware = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
    assert healing.aware(naive).tzinfo == UTC
    assert healing.aware(aware) is aware
    assert healing._start_after(SimpleNamespace(config_snapshot={})) is None
    assert (
        healing._start_after(
            SimpleNamespace(config_snapshot={"start_after": "2026-12-05T10:00:00+00:00"})
        )
        == aware
    )


class _RecoveryDb(_Db):
    async def scalar(self, _query):
        return None


@pytest.mark.asyncio
async def test_stage_recovery_explains_budget_failures_gates_intervention_retries_and_completion():
    db = _RecoveryDb()
    run = SimpleNamespace(status="running")
    budget = await healing._stage_recovery(
        db, SimpleNamespace(status="budget_exceeded"), SimpleNamespace(stage_key="data")
    )
    assert (budget.state, budget.action) == ("needs_you", "raise_budget")

    assert (await healing._stage_recovery(db, run, None)).state == "none"
    failed = await healing._stage_recovery(db, run, _stage(healing.FAILURE_ABANDONED))
    assert failed.action == "rerun"
    stopped = await healing._stage_recovery(
        db, run, SimpleNamespace(status="STOPPED", stage_key="data")
    )
    assert stopped.reason == "The data stage was stopped. Rerun it to continue."
    gate = await healing._stage_recovery(
        db,
        run,
        SimpleNamespace(status="RUNNING", stage_key="data", open_gate={"id": "gate"}),
    )
    assert gate.action == "answer_gate"
    intervention = await healing._stage_recovery(
        db,
        run,
        SimpleNamespace(
            status="RUNNING",
            stage_key="data",
            open_gate=None,
            engine_run_id=None,
            intervention_since=datetime.now(UTC),
            create_unconfirmed_since=None,
        ),
    )
    assert intervention.state == "needs_intervention"
    confirming = await healing._stage_recovery(
        db,
        run,
        SimpleNamespace(
            status="PENDING",
            stage_key="data",
            open_gate=None,
            engine_run_id=None,
            intervention_since=None,
            create_unconfirmed_since=datetime.now(UTC),
        ),
    )
    assert confirming.state == "healing"
    completed = await healing._stage_recovery(
        db, run, SimpleNamespace(status="COMPLETED", stage_key="data")
    )
    assert completed.action == "accept"
    done = await healing._stage_recovery(
        db,
        SimpleNamespace(status="completed"),
        SimpleNamespace(status="ACCEPTED", stage_key="data"),
    )
    assert done.action == "redo"


@pytest.mark.asyncio
async def test_healing_recovery_describes_a_system_retry_and_waiting_pi_questions():
    decision = SimpleNamespace(action="rerun", actor="system", payload={"max_heals": 3})
    previous = _stage(FAILURE_ENGINE_RUN_LOST)
    previous.status = "FAILED"
    previous.step_key = "fit"
    current = SimpleNamespace(
        status="PENDING",
        stage_key="hypothesis",
        open_gate=None,
        engine_run_id="engine",
        intervention_since=None,
        create_unconfirmed_since=None,
        origin_decision_id="decision",
        prior_stage_run_id="previous",
        config_snapshot={"start_after": "2026-12-05T10:00:00+00:00"},
    )
    db = _Db({"decision": decision, "previous": previous})
    retry = await healing._stage_recovery(db, SimpleNamespace(status="running"), current)
    assert (retry.state, retry.attempt, retry.max_attempts) == ("healing", 1, 3)
    assert retry.next_try_at == datetime(2026, 12, 5, 10, 0, tzinfo=UTC)

    charter = await healing._recovery(
        db,
        SimpleNamespace(status="running"),
        None,
        SimpleNamespace(kind="charter"),
    )
    assert charter.action == "endorse_charter"
    answer = await healing._recovery(
        db,
        SimpleNamespace(status="awaiting_review"),
        None,
        SimpleNamespace(kind="stage_outcome"),
    )
    assert answer.action == "answer_pi"
    unchanged = await healing._recovery(
        db,
        SimpleNamespace(status="completed"),
        None,
        SimpleNamespace(kind="charter"),
    )
    assert (unchanged.state, unchanged.reason, unchanged.action) == ("none", "", None)
    assert await healing.recoveries_for(db, []) == {}


@pytest.mark.asyncio
async def test_stop_pause_and_missing_file_guards_do_not_override_researcher_control():
    assert healing.max_heals(SimpleNamespace(settings=SimpleNamespace(stage_max_heals=4))) == 4
    assert await healing._stop_requested(
        _Db(), SimpleNamespace(status="stopped"), SimpleNamespace(id="stage")
    )

    class StopDb(_Db):
        async def scalar(self, _query):
            return "stop-id"

    assert await healing._stop_requested(
        StopDb(), SimpleNamespace(status="running"), SimpleNamespace(id="stage")
    )

    now = datetime.now(UTC)
    paused = SimpleNamespace(
        payload={"status": "paused"},
        created_at=now,
    )

    class EventDb(_Db):
        async def scalar(self, _query):
            return paused

    assert await healing._researcher_paused(
        EventDb(), SimpleNamespace(id="run"), SimpleNamespace(created_at=now)
    )
    assert not await healing._researcher_paused(
        _RecoveryDb(), SimpleNamespace(id="run"), SimpleNamespace(created_at=now)
    )

    first_id = "00000000-0000-0000-0000-000000000001"
    second_id = "00000000-0000-0000-0000-000000000002"
    refs = [
        SimpleNamespace(artifact_id=first_id, schema_id="platform.dataset/v1", sha256="a" * 64),
        SimpleNamespace(artifact_id=second_id, schema_id="run.result/v1", sha256="b" * 64),
    ]

    class Files:
        async def exists(self, key):
            return key == "present"

    class Rows(_Db):
        async def get(self, _model, key):
            if str(key) == first_id:
                return None
            return SimpleNamespace(storage_key="missing")

    gone = await healing._gone(Rows(), SimpleNamespace(file_store=Files()), refs)
    assert gone == refs

    app_state = SimpleNamespace(settings=SimpleNamespace(stage_max_heals=2))
    assert not await healing.after_stage_failed(
        _RecoveryDb(), app_state, SimpleNamespace(status="running"), _stage("BROKEN"), was="paused"
    )
