from uuid import UUID

import pytest
from logos_contract import Phase
from sqlalchemy import select

from management.research.engines.client import EngineUnavailable
from management.research.models import ResearchRun, RunEvent, StageRun
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import (
    MAX_BUDGET,
    RUN_BUDGET,
    make_scheduled_stages_due,
    open_pipeline_api,
)

#: Budgets a researcher raises a run to: both above a new run's own.
RAISED = RUN_BUDGET + 4_000_000
TOP_UP = RUN_BUDGET + 2_000_000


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


async def test_interrupted_engine_run_is_resumed_with_keys(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].interrupt(stage.engine_run_id)

    (resume,) = fakes["hypothesis"].resumes
    assert resume.models.stage.api_key.get_secret_value() == "model-test-secret"
    assert resume.models.review.api_key.get_secret_value() == "model-test-secret"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"
    assert (await run_row(harness, run)).status == "running"


async def test_researcher_pause_is_not_resumed(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        row.status = "paused"
        await db.commit()
    await fakes["hypothesis"].interrupt(stage.engine_run_id)
    assert fakes["hypothesis"].resumes == []


async def test_lost_engine_run_fails_stage_and_the_platform_reruns_it(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)

    response = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert response.status_code == 200, response.text
    assert response.json()["data"]["status"] == "running"  # healing: the run does not end
    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
        assert failed.status == "FAILED" and failed.failure["code"] == "engine_run_lost"

    from management.research.pi.service import sweep  # noqa: PLC0415

    await make_scheduled_stages_due(harness, run["id"])
    await sweep(harness.app.state)
    assert len(fakes["hypothesis"].requests) == 2
    assert fakes["hypothesis"].requests[1].inputs.prior_engine_run_id is None


async def test_unreadable_engine_state_fails_stage_with_retry_message(api, monkeypatch):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)

    async def bad_state(_engine_run_id):
        error = EngineUnavailable("Engine is unavailable")
        error.status_code = 500
        raise error

    monkeypatch.setattr(harness.app.state.engines.get("hypothesis"), "get_run", bad_state)
    response = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )

    assert response.status_code == 200, response.text
    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
        assert failed.status == "FAILED"
        assert failed.failure["code"] == "engine_run_lost"
        assert "invalid run state" in failed.failure["message"].lower()
        assert "retry" in failed.failure["message"].lower()


async def test_engine_sweep_fails_a_stage_on_an_unreadable_state(api, monkeypatch):
    from management.research.orchestrator import _check_stage_on_engine  # noqa: PLC0415

    harness, _, _, _, run, _ = api
    stage = await stage_row(harness, run)

    async def bad_state(_engine_run_id):
        error = EngineUnavailable("Engine is unavailable", status_code=500)
        raise error

    monkeypatch.setattr(harness.app.state.engines.get("hypothesis"), "get_run", bad_state)
    await _check_stage_on_engine(
        harness.app.state,
        stage.id,
        UUID(run["id"]),
        stage.engine_key,
        stage.engine_run_id,
        stage.last_source_seq,
    )

    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
        assert failed.status == "FAILED"
        assert failed.failure["code"] == "engine_run_lost"
        assert "retry" in failed.failure["message"].lower()


async def test_tokens_over_budget_pauses_engine_and_a_top_up_continues(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=RUN_BUDGET)

    assert fakes["hypothesis"].pauses == [stage.engine_run_id]
    assert (await run_row(harness, run)).status == "budget_exceeded"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "paused"

    for bad in (RUN_BUDGET, RUN_BUDGET - 1_000_000, MAX_BUDGET + 1):
        rejected = await client.post(
            run_url(project, run, "/budget"), json={"token_budget": bad}, headers=headers
        )
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "BUDGET_OUT_OF_RANGE"

    raised = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": RAISED}, headers=headers
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["data"]["status"] == "running"
    assert raised.json()["data"]["token_budget"] == RAISED
    (resume,) = fakes["hypothesis"].resumes
    assert resume.models.stage.api_key.get_secret_value() == "model-test-secret"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"
    async with harness.factory() as db:
        assert (await db.get(ResearchRun, UUID(run["id"]))).token_budget == RAISED
        event = await db.scalar(select(RunEvent).where(RunEvent.type == "budget.updated"))
        assert event.payload == {"token_budget": RAISED, "previous_token_budget": RUN_BUDGET}


async def test_raise_budget_resumes_a_budget_paused_stage(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    # The last call went past the budget: the run used more than it had.
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=RUN_BUDGET + 10)
    row = await run_row(harness, run)
    assert row.status == "budget_exceeded" and row.tokens_used == RUN_BUDGET + 10

    # Five tokens above the budget but below what the run already used.
    low = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": RUN_BUDGET + 5}, headers=headers
    )
    assert low.status_code == 422

    raised = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": TOP_UP}, headers=headers
    )
    assert raised.status_code == 200, raised.text
    (resume,) = fakes["hypothesis"].resumes
    assert resume.token_budget == TOP_UP - (RUN_BUDGET + 10)  # the tokens the run has left now
    assert (await run_row(harness, run)).status == "running"


async def test_an_engine_that_pauses_on_budget_puts_the_run_in_budget_exceeded(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    async with harness.factory() as db:
        (await db.get(StageRun, stage.id)).tokens_used = RUN_BUDGET
        (await db.get(ResearchRun, UUID(run["id"]))).tokens_used = RUN_BUDGET
        await db.commit()
    await fakes["hypothesis"].pause_for_budget(stage.engine_run_id)

    assert (await run_row(harness, run)).status == "budget_exceeded"
    assert fakes["hypothesis"].pauses == [] and fakes["hypothesis"].resumes == []


async def test_a_budget_pause_after_a_raise_resumes_the_stage(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=1_000)
    # The researcher raises while the engine still runs; the engine then stops at its old limit.
    raised = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": TOP_UP}, headers=headers
    )
    assert raised.status_code == 200 and fakes["hypothesis"].resumes == []
    await fakes["hypothesis"].pause_for_budget(stage.engine_run_id)

    (resume,) = fakes["hypothesis"].resumes
    assert resume.token_budget == TOP_UP - 1_000
    assert (await run_row(harness, run)).status == "running"


async def test_resume_after_an_interruption_sends_the_tokens_left(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=250_000)
    await fakes["hypothesis"].interrupt(stage.engine_run_id)
    (resume,) = fakes["hypothesis"].resumes
    assert resume.token_budget == RUN_BUDGET - 250_000


async def test_budget_needs_csrf_and_project_scope(api):
    _, client, _, project, run, _ = api
    response = await client.post(run_url(project, run, "/budget"), json={"token_budget": RAISED})
    assert response.status_code in {401, 403}


async def test_sync_asks_the_engine_without_popper(api):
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
    # The researcher paused it: the Platform does not start it again behind their back.
    assert lost.json()["data"]["status"] == "failed"
    assert lost.json()["data"]["recovery"]["action"] == "rerun"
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
    assert lost.json()["data"]["status"] == "running"  # healing: the run does not end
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
        json={"token_budget": RAISED},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["data"]["status"] == "running"
    async with harness.factory() as db:
        started = await db.get(StageRun, stage.id)
        # The fake engine answers the repeated create with the run it already has.
        assert started.engine_run_id == stage.engine_run_id
        assert (await db.get(ResearchRun, UUID(run["id"]))).token_budget == RAISED


async def test_sweep_detects_a_lost_engine_run(api):
    """The sweep never asked the engine, so a lost run stayed RUNNING."""
    from management.research.pi.service import sweep

    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)
    await sweep(harness.app.state)
    async with harness.factory() as db:
        failed = await db.get(StageRun, stage.id)
    assert failed.status == "FAILED" and failed.failure["code"] == "engine_run_lost"
    assert (await run_row(harness, run)).status == "running"  # healing: the run does not end


async def test_sweep_survives_an_unreachable_engine(api):
    """A transport error while checking a stage must not kill the sweep."""
    from management.research.pi.service import sweep

    harness, _, _, _, run, fakes = api
    fakes["hypothesis"].set_unreachable(True)
    await sweep(harness.app.state)
    assert (await stage_row(harness, run)).status == "RUNNING"


async def test_pause_of_a_lost_engine_run_does_not_say_paused(api):
    """Pause answered 'Run paused' for a run it had just failed."""
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)
    response = await client.post(
        run_url(project, run, "/pause"), headers=mutation_headers(session["csrf_token"])
    )
    body = response.json()
    assert body["data"]["status"] == "failed"  # the researcher paused it: no automatic rerun
    assert "Run paused" not in body["message"] and body["message"] == "Run marked failed"


async def test_sweeper_starts_without_a_pi_service(tmp_path, monkeypatch):
    """The sweeper (restarts, resumes) ran only when the PI was configured."""
    import asyncio

    import management.main as main

    started = []

    async def fake_sweep_forever(app_state, interval=60.0):
        started.append(app_state)

    monkeypatch.setattr(main, "sweep_forever", fake_sweep_forever)
    async with open_pipeline_api(tmp_path) as (harness, *_):
        assert harness.app.state.settings.pi_service is None
        async with harness.app.router.lifespan_context(harness.app):
            await asyncio.sleep(0.05)
    assert started
