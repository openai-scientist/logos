"""Admission: an engine runs at most `max_active_runs_per_engine` stages at once; the next ones
stay PENDING, with no engine call, and the sweep starts them in creation order as slots open."""

from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.models import StageRun
from management.research.orchestrator import start_scheduled_stages
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import open_pipeline_api


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


async def new_run(client, session) -> dict:
    """A run in a project of its own, started through the API."""
    project = await create_project(client, session, name="Another study")
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def first_stage(harness, run) -> StageRun:
    async with harness.factory() as db:
        return await db.scalar(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))


async def test_a_run_beyond_the_limit_stays_pending_and_starts_when_a_slot_opens(api):
    harness, client, session, _, first, fakes = api
    engine = fakes["hypothesis"]
    await harness.set_platform(max_active_runs_per_engine=1)

    second = await new_run(client, session)

    waiting = await first_stage(harness, second)
    assert waiting.status == "PENDING" and waiting.engine_run_id is None
    assert len(engine.requests) == 1  # no engine call for the queued stage
    await start_scheduled_stages(harness.app.state)
    assert len(engine.requests) == 1  # the slot is still taken

    running = await first_stage(harness, first)
    await engine.fail(running.engine_run_id, "STEP_OUTPUT_INVALID", "The output was invalid")
    await start_scheduled_stages(harness.app.state)

    assert len(engine.requests) == 2
    started = await first_stage(harness, second)
    assert started.status == "RUNNING" and started.engine_run_id is not None


async def test_queued_stages_start_in_the_order_they_were_created(api):
    harness, client, session, _, first, fakes = api
    engine = fakes["hypothesis"]
    await harness.set_platform(max_active_runs_per_engine=1, max_active_runs_per_user=3)
    second = await new_run(client, session)
    third = await new_run(client, session)

    running = await first_stage(harness, first)
    await engine.fail(running.engine_run_id, "STEP_OUTPUT_INVALID", "The output was invalid")
    await start_scheduled_stages(harness.app.state)

    assert (await first_stage(harness, second)).status == "RUNNING"
    waiting = await first_stage(harness, third)
    assert waiting.status == "PENDING" and waiting.engine_run_id is None
    assert len(engine.requests) == 2


async def test_a_stage_at_a_researcher_gate_holds_no_slot(api):
    harness, client, session, _, first, fakes = api
    engine = fakes["hypothesis"]
    await harness.set_platform(max_active_runs_per_engine=1)
    running = await first_stage(harness, first)
    await engine.open_question_gate(
        running.engine_run_id, step_key="work", options=["a", "b"], default="a"
    )
    assert (await first_stage(harness, first)).waiting_input is True

    second = await new_run(client, session)

    assert (await first_stage(harness, second)).engine_run_id is not None
    assert len(engine.requests) == 2


async def test_the_default_limit_lets_other_engines_and_a_second_run_start(api):
    harness, client, session, _, _, fakes = api

    second = await new_run(client, session)

    assert (await first_stage(harness, second)).engine_run_id is not None
    assert len(fakes["hypothesis"].requests) == 2
