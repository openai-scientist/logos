"""A stopped run leaves `stopped` only by the researcher's rerun or send-back, never by chance.

`stopped` is not in `FINISHED_RUN_STATUSES`, so the guards that test that tuple let a stopped run
through. Each route below is stopped by another check. These tests pin that.
"""

from uuid import UUID

import pytest
from sqlalchemy import select

from management.core.errors import APIError
from management.research.models import ResearchRun, StageRun
from management.research.orchestrator import apply_engine_event
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import lifecycle, open_pipeline_api


@pytest.fixture
async def stopped(tmp_path):
    async with open_pipeline_api(tmp_path) as (harness, client, session, project, run, fakes):
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
        headers = mutation_headers(session["csrf_token"])
        response = await client.post(f"{base}/stop", headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["data"]["status"] == "stopped"
        yield harness, client, base, headers, run


async def _status(client, base):
    return (await client.get(base)).json()["data"]["status"]


async def test_pause_resume_and_budget_do_not_move_a_stopped_run(stopped):
    _, client, base, headers, _ = stopped
    paused = await client.post(f"{base}/pause", headers=headers)
    assert (paused.status_code, paused.json()["error"]["code"]) == (409, "STAGE_STATE_CONFLICT")
    resumed = await client.post(f"{base}/resume", headers=headers)
    assert resumed.status_code == 200 and resumed.json()["data"]["status"] == "stopped"
    raised = await client.post(f"{base}/budget", json={"token_budget": 5_000_000}, headers=headers)
    assert (raised.status_code, raised.json()["error"]["code"]) == (409, "RUN_FINISHED")
    assert await _status(client, base) == "stopped"


async def test_a_late_engine_event_does_not_move_a_stopped_run(stopped):
    harness, client, base, _, run = stopped
    async with harness.factory() as db:
        stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))
        assert stage.status == "STOPPED"
        phase = lifecycle("run.phase_changed", phase="drafting", payload={"from": "reviewing"})
        await apply_engine_event(db, stage, phase)
        failed = lifecycle("run.failed", phase="failed", payload={"code": "x", "message": "x"})
        with pytest.raises(APIError) as refused:  # a stopped stage cannot fail or publish
            await apply_engine_event(db, stage, failed)
        assert refused.value.code == "STAGE_STATE_CONFLICT"
        row = await db.get(ResearchRun, UUID(run["id"]))
        assert row.status == "stopped" and stage.status == "STOPPED"
    assert await _status(client, base) == "stopped"


async def test_a_stopped_run_starts_no_stage_unless_the_researcher_reruns_it(stopped):
    harness, client, base, headers, run = stopped
    async with harness.factory() as db:
        before = len(list(await db.scalars(select(StageRun.id))))
    await client.post(f"{base}/pause", headers=headers)
    await client.post(f"{base}/resume", headers=headers)
    async with harness.factory() as db:
        assert len(list(await db.scalars(select(StageRun.id)))) == before
        stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))
    # The researcher's rerun is the one way out, and it is allowed on purpose.
    rerun = await client.post(f"{base}/stages/{stage.id}/rerun", json={}, headers=headers)
    assert rerun.status_code == 200, rerun.text
    assert await _status(client, base) == "running"
