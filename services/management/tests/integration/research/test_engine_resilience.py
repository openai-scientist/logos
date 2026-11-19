from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.engines.client import EngineUnavailable
from management.research.models import ResearchRun, RunEvent, StageRun
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import (
    MAX_BUDGET,
    RUN_BUDGET,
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
