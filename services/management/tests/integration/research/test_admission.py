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


async def stage_of(harness, run, key) -> StageRun:
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run["id"]), StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
        )


async def accept_hypothesis(harness, client, session, fakes, run) -> None:
    """Complete the hypothesis stage of ``run`` on its fake engine and accept it."""
    url = f"{PROJECTS}/{run['project_id']}/runs/{run['id']}"
    stage = await stage_of(harness, run, "hypothesis")
    await fakes["hypothesis"].open_review_gate(stage.engine_run_id)
    current = (await client.get(url)).json()["data"]["current_stage"]
    headers = mutation_headers(session["csrf_token"])
    approved = await client.post(
        f"{url}/stages/{current['stage_run_id']}/gates/{current['open_gate']['gate_id']}",
        json={"action": "approve"},
        headers=headers,
    )
    assert approved.status_code == 200, approved.text
    accepted = await client.post(
        f"{url}/stages/{current['stage_run_id']}/accept",
        json={"selection": {"hypothesis_ids": ["H1"]}},
        headers=headers,
    )
    assert accepted.status_code == 200, accepted.text


async def test_a_stage_queued_after_an_accept_starts_when_a_slot_opens(api):
    harness, client, session, _, first, fakes = api
    await harness.set_platform(max_active_runs_per_engine=1, max_active_runs_per_user=3)
    await accept_hypothesis(harness, client, session, fakes, first)
    holder = await stage_of(harness, first, "experiment_design")
    assert holder.engine_run_id is not None  # the first run holds the only slot of the engine

    second = await new_run(client, session)
    await accept_hypothesis(harness, client, session, fakes, second)

    waiting = await stage_of(harness, second, "experiment_design")
    assert waiting.status == "PENDING" and waiting.engine_run_id is None
    await start_scheduled_stages(harness.app.state)
    assert (await stage_of(harness, second, "experiment_design")).engine_run_id is None

    await fakes["experiment_design"].fail(
        holder.engine_run_id, "STEP_OUTPUT_INVALID", "The output was invalid"
    )
    await start_scheduled_stages(harness.app.state)

    started = await stage_of(harness, second, "experiment_design")
    assert started.status == "RUNNING" and started.engine_run_id is not None
