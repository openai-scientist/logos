"""State-machine gaps found by reading the Platform: each test asserts the CORRECT behaviour.

A failing test here is a reproduced defect.
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from logos_contract import Phase
from sqlalchemy import select

from management.research.models import ResearchRun, StageRun
from management.research.orchestrator import (
    detect_lost_engine_runs,
    restart_unreached_stages,
)
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline_api


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


def csrf(session):
    return mutation_headers(session["csrf_token"])


async def stage_row(harness, run):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run["id"]))
            .order_by(StageRun.created_at.desc())
        )


async def run_row(harness, run):
    async with harness.factory() as db:
        return await db.get(ResearchRun, UUID(run["id"]))


async def start_run(client, session, project):
    return await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Another topic",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=csrf(session),
    )


# --- abandon -----------------------------------------------------------------------------


# --- a terminal event the Platform never received ----------------------------------------


@pytest.mark.parametrize("ended", ["failed", "cancelled"])
async def test_engine_run_ended_without_its_event_fails_the_stage(api, ended):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    fake = fakes["hypothesis"]
    fake._closed.add(stage.engine_run_id)  # the outbox gave up: no event reaches the Platform
    if ended == "failed":
        await fake.fail(stage.engine_run_id, "llm_error", "Model call failed")
    else:
        await fake.to_phase(stage.engine_run_id, Phase.cancelled)
    assert fake.states[stage.engine_run_id].phase == ended
    assert (await stage_row(harness, run)).status == "RUNNING"

    await detect_lost_engine_runs(harness.app.state)

    async with harness.factory() as db:
        after = await db.get(StageRun, stage.id)
    assert after.status == "FAILED", f"engine run is {ended} but the stage is {after.status}"
    # A lost final event is transient: the Platform reruns the stage, so the run goes on.
    expected = "running" if ended == "cancelled" else "failed"
    assert (await run_row(harness, run)).status == expected


# --- a stopped run -----------------------------------------------------------------------


# --- a stage whose engine stays unreachable ----------------------------------------------


async def test_a_stage_unreached_for_days_ends_failed_with_a_code(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    await harness.engines.get("hypothesis").capabilities()  # warm the cache
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.status, row.engine_run_id, row.phase = "PENDING", None, None
        row.create_unconfirmed_since = datetime.now(UTC) - timedelta(days=3)
        await db.commit()
    fakes["hypothesis"].set_unreachable(True)

    for _ in range(5):
        await restart_unreached_stages(harness.app.state)

    async with harness.factory() as db:
        after = await db.get(StageRun, stage.id)
    assert after.status == "FAILED", f"stage is {after.status} after 3 days without its engine"
    assert (after.failure or {}).get("code")
    # An unreachable engine is transient: the Platform schedules a rerun, so the run goes on.
    assert (await run_row(harness, run)).status == "running"


# --- an engine restart while a gate is open ----------------------------------------------


# --- a charter consultation the PI never answers -----------------------------------------


# --- stop when the engine cannot take the cancel --------------------------------------


# --- a run that stopped on budget blocks the project ------------------------------------
