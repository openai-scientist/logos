from decimal import Decimal
from uuid import UUID

import pytest
from logos_contract import Phase
from sqlalchemy import select

from management.research.models import ResearchRun, RunEvent, StageRun
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline_api


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def stage_row(harness, run):
    async with harness.factory() as db:
        return await db.scalar(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))


async def run_row(harness, run):
    async with harness.factory() as db:
        return await db.get(ResearchRun, UUID(run["id"]))


async def test_p2_interrupted_engine_run_is_resumed_with_keys(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].interrupt(stage.engine_run_id)

    (resume,) = fakes["hypothesis"].resumes
    assert resume.models.stage.api_key.get_secret_value() == "model-test-secret"
    assert resume.models.review.api_key.get_secret_value() == "model-test-secret"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"
    assert (await run_row(harness, run)).status == "running"


async def test_p2_researcher_pause_is_not_resumed(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        row.status = "paused"
        await db.commit()
    await fakes["hypothesis"].interrupt(stage.engine_run_id)
    assert fakes["hypothesis"].resumes == []


async def test_p2_lost_engine_run_fails_stage_and_rerun_works(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)

    response = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert response.status_code == 200, response.text
    assert response.json()["data"]["status"] == "failed"
    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
        assert failed.status == "FAILED" and failed.failure["code"] == "engine_run_lost"

    rerun = await client.post(
        run_url(project, run, f"/stages/{stage.id}/rerun"),
        json={},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert rerun.status_code == 200, rerun.text
    assert len(fakes["hypothesis"].requests) == 2
    assert fakes["hypothesis"].requests[1].inputs.prior_engine_run_id is None


async def test_p3_cost_over_budget_pauses_engine_and_p1_continues(api):
    harness, client, session, project, run, fakes = api
    await harness.set_platform(run_budget_enforced=True)
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_cost(stage.engine_run_id, Decimal("5"))

    assert fakes["hypothesis"].pauses == [stage.engine_run_id]
    assert (await run_row(harness, run)).status == "budget_exceeded"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "paused"

    for bad in ("5", "4", "21"):
        rejected = await client.post(
            run_url(project, run, "/budget"), json={"budget_usd": bad}, headers=headers
        )
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "BUDGET_OUT_OF_RANGE"

    raised = await client.post(
        run_url(project, run, "/budget"), json={"budget_usd": "8"}, headers=headers
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["data"]["status"] == "running"
    (resume,) = fakes["hypothesis"].resumes
    assert resume.models.stage.api_key.get_secret_value() == "model-test-secret"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"
    async with harness.factory() as db:
        assert (await db.get(ResearchRun, UUID(run["id"]))).budget_usd == Decimal("8")
        event = await db.scalar(select(RunEvent).where(RunEvent.type == "budget.updated"))
        assert event.payload["budget_usd"] == "8"
        assert Decimal(event.payload["previous_usd"]) == Decimal("5")


async def test_p1_budget_needs_csrf_and_project_scope(api):
    _, client, _, project, run, _ = api
    response = await client.post(run_url(project, run, "/budget"), json={"budget_usd": "8"})
    assert response.status_code in {401, 403}


async def test_p4_sync_asks_the_engine_without_popper(api):
    _, client, session, project, run, fakes = api
    fakes["hypothesis"].set_unreachable(True)
    down = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert down.status_code == 503 and down.json()["error"]["code"] == "ENGINE_UNAVAILABLE"
    fakes["hypothesis"].set_unreachable(False)
    ok = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert ok.status_code == 200 and ok.json()["data"]["status"] == "running"


async def test_researcher_pause_reaches_engine_and_is_not_auto_resumed(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    paused = await client.post(
        run_url(project, run, "/pause"), headers=mutation_headers(session["csrf_token"])
    )
    assert paused.status_code == 200, paused.text
    assert paused.json()["data"]["status"] == "paused"
    assert fakes["hypothesis"].pauses == [stage.engine_run_id]
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "paused"

    await fakes["hypothesis"].interrupt(stage.engine_run_id)
    assert fakes["hypothesis"].resumes == []
    assert (await run_row(harness, run)).status == "paused"


async def test_researcher_resume_sends_keys_to_engine(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await client.post(run_url(project, run, "/pause"), headers=headers)

    resumed = await client.post(run_url(project, run, "/resume"), headers=headers)
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["data"]["status"] == "running"
    (resume,) = fakes["hypothesis"].resumes
    assert resume.models.stage.api_key.get_secret_value() == "model-test-secret"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"


async def test_pause_and_resume_of_a_lost_engine_run_fail_the_stage(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)

    lost = await client.post(run_url(project, run, "/pause"), headers=headers)
    assert lost.status_code == 200, lost.text
    assert lost.json()["data"]["status"] == "failed"
    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
        assert failed.status == "FAILED" and failed.failure["code"] == "engine_run_lost"


async def test_resume_of_a_lost_engine_run_fails_the_stage(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await client.post(run_url(project, run, "/pause"), headers=headers)
    fakes["hypothesis"].forget(stage.engine_run_id)

    lost = await client.post(run_url(project, run, "/resume"), headers=headers)
    assert lost.status_code == 200, lost.text
    assert lost.json()["data"]["status"] == "failed"
    async with harness.factory() as db:
        assert (await db.get(StageRun, stage.id)).failure["code"] == "engine_run_lost"


async def test_pause_with_unreachable_engine_keeps_the_run_running(api):
    _, client, session, project, run, fakes = api
    fakes["hypothesis"].set_unreachable(True)
    down = await client.post(
        run_url(project, run, "/pause"), headers=mutation_headers(session["csrf_token"])
    )
    assert down.status_code == 503 and down.json()["error"]["code"] == "ENGINE_UNAVAILABLE"
    fakes["hypothesis"].set_unreachable(False)
    state = await client.get(run_url(project, run))
    assert state.json()["data"]["status"] == "running"


async def test_pause_of_a_stage_that_is_not_on_an_engine_is_a_conflict(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.status = "COMPLETED"
        await db.commit()
    conflict = await client.post(
        run_url(project, run, "/pause"), headers=mutation_headers(session["csrf_token"])
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "STAGE_STATE_CONFLICT"
    assert fakes["hypothesis"].pauses == []
    assert (await run_row(harness, run)).status == "running"


async def test_resume_of_a_stage_that_is_not_on_an_engine_is_a_conflict(api):
    harness, client, session, project, run, _ = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await client.post(run_url(project, run, "/pause"), headers=headers)
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.status = "COMPLETED"
        await db.commit()
    conflict = await client.post(run_url(project, run, "/resume"), headers=headers)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "STAGE_STATE_CONFLICT"
    assert (await run_row(harness, run)).status == "paused"


async def test_pause_the_engine_refuses_answers_502_and_keeps_the_run_running(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    # An ended engine run answers 409 RUN_CLOSED to a pause.
    fakes["hypothesis"].states[stage.engine_run_id].phase = Phase.published
    refused = await client.post(
        run_url(project, run, "/pause"), headers=mutation_headers(session["csrf_token"])
    )
    assert refused.status_code == 502
    assert refused.json()["error"]["code"] == "ENGINE_BAD_RESPONSE"
    assert (await run_row(harness, run)).status == "running"


async def test_a_stage_waiting_at_an_open_gate_can_be_paused_and_resumed(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].open_question_gate(
        stage.engine_run_id, step_key="work", options=["a", "b"], default="a"
    )
    assert (await run_row(harness, run)).status == "awaiting_review"

    paused = await client.post(run_url(project, run, "/pause"), headers=headers)
    assert paused.status_code == 200, paused.text
    assert paused.json()["data"]["status"] == "paused"
    assert fakes["hypothesis"].pauses == [stage.engine_run_id]

    resumed = await client.post(run_url(project, run, "/resume"), headers=headers)
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["data"]["status"] == "awaiting_review"


async def test_a_budget_top_up_starts_a_stage_that_never_reached_the_engine(api):
    harness, client, session, project, run, _ = api
    stage = await stage_row(harness, run)
    # The state a run is in when the budget stopped it before the engine got the stage.
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.engine_run_id = None
        run_model = await db.get(ResearchRun, UUID(run["id"]))
        run_model.status = "budget_exceeded"
        await db.commit()

    raised = await client.post(
        run_url(project, run, "/budget"),
        json={"budget_usd": "8"},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["data"]["status"] == "running"
    async with harness.factory() as db:
        started = await db.get(StageRun, stage.id)
        # The fake engine answers the repeated create with the run it already has.
        assert started.engine_run_id == stage.engine_run_id
        assert (await db.get(ResearchRun, UUID(run["id"]))).budget_usd == Decimal("8")
