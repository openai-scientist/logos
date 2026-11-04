"""A stage that works longer than the project's stage limit is asked to finish, and fails and is not
rerun by itself only when the engine does not end it within the grace; a stage at a researcher
gate is asked like the others but is never recorded as stalled."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import select, update

from management.projects.models import ProjectSetting
from management.research.healing import classify
from management.research.models import ResearchRun, RunEvent, StageRun
from management.research.orchestrator import (
    _sweep_candidates,  # noqa: PLC2701 - the candidates are the unit under test
    detect_lost_engine_runs,
)
from management.research.stage_runs import append_run_event
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline_api


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


async def latest_stage(harness, run):
    async with harness.factory() as db:
        return (
            await db.scalars(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(run["id"]))
                .order_by(StageRun.created_at.desc())
            )
        ).first()


async def all_stages(harness, run):
    async with harness.factory() as db:
        return list(
            await db.scalars(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))
        )


async def event_types(harness, run):
    async with harness.factory() as db:
        return [
            row.type
            for row in await db.scalars(select(RunEvent).where(RunEvent.run_id == UUID(run["id"])))
        ]


async def started_minutes_ago(harness, run, minutes):
    """The stage started `minutes` ago and has shown nothing since."""
    then = datetime.now(UTC) - timedelta(minutes=minutes)
    async with harness.factory() as db:
        await db.execute(
            update(RunEvent).where(RunEvent.run_id == UUID(run["id"])).values(created_at=then)
        )
        await db.execute(
            update(StageRun)
            .where(StageRun.research_run_id == UUID(run["id"]))
            .values(created_at=then)
        )
        await db.commit()


async def gate_between(harness, run, opened_ago, closed_ago):
    """A researcher gate open from `opened_ago` to `closed_ago` minutes ago (None: still open)."""
    stage = await latest_stage(harness, run)
    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        stage = await db.get(StageRun, stage.id)
        append_run_event(db, row, stage, "run.gate_opened", {"gate_id": "g1"})
        if closed_ago is not None:
            append_run_event(db, row, stage, "run.gate_closed", {"gate_id": "g1"})
        else:
            stage.waiting_input = True
        await db.flush()
        for kind, ago in (("run.gate_opened", opened_ago), ("run.gate_closed", closed_ago)):
            if ago is not None:
                await db.execute(
                    update(RunEvent)
                    .where(RunEvent.run_id == row.id, RunEvent.type == kind)
                    .values(created_at=datetime.now(UTC) - timedelta(minutes=ago))
                )
        await db.commit()


async def set_stage_limit(harness, project, value):
    async with harness.factory() as db:
        db.add(
            ProjectSetting(
                project_id=UUID(project["id"]), version=1, sections={"runs": {"stage_limit": value}}
            )
        )
        await db.commit()


def row(code):
    return type("Row", (), {"failure": {"code": code}, "step_key": "work"})()


def test_a_stage_that_hit_its_time_limit_is_not_healed():
    assert classify(row("STAGE_TIME_LIMIT"), None) == "defect"
    assert classify(row("STAGE_TIME_LIMIT"), row("STAGE_TIME_LIMIT")) == "defect"


async def finish_asked_seconds_ago(harness, stage, seconds):
    async with harness.factory() as db:
        await db.execute(
            update(StageRun)
            .where(StageRun.id == stage.id)
            .values(finish_asked_at=datetime.now(UTC) - timedelta(seconds=seconds))
        )
        await db.commit()


@pytest.mark.parametrize(
    ("limit", "ends"), [("60", True), ("120", True), ("30", True), ("none", False)]
)
async def test_a_stage_over_the_limit_is_asked_to_finish_and_fails_only_after_the_grace(
    api, limit, ends
):
    harness, client, _, project, run, fakes = api
    await set_stage_limit(harness, project, limit)
    stage = await latest_stage(harness, run)
    await started_minutes_ago(harness, run, 3 * 60 + 5)

    await detect_lost_engine_runs(harness.app.state)

    after = await latest_stage(harness, run)
    assert after.status == "RUNNING" and after.failure is None
    asked = fakes["hypothesis"].finishes
    if not ends:
        assert asked == [] and after.finish_asked_at is None  # `none` never asks
        return
    assert len(asked) == 1 and asked[0][0] == stage.engine_run_id
    assert f"time limit of {limit} minutes" in asked[0][1]
    assert after.finish_asked_at is not None

    # The engine never answers again: inside the grace the stage keeps running, past it the
    # time of the first request (stored) ends it.
    fakes["hypothesis"].set_unreachable(True)
    await finish_asked_seconds_ago(harness, stage, 100)
    await detect_lost_engine_runs(harness.app.state)
    assert (await latest_stage(harness, run)).status == "RUNNING"

    await finish_asked_seconds_ago(harness, stage, 301)
    await detect_lost_engine_runs(harness.app.state)
    after = await latest_stage(harness, run)
    assert after.status == "FAILED"
    assert after.failure["code"] == "STAGE_TIME_LIMIT"
    assert f"more than {limit} minutes" in after.failure["message"]
    assert "stage limit" in after.failure["message"]
    assert len(await all_stages(harness, run)) == 1  # no rerun by itself
    assert "stage.healing" not in await event_types(harness, run)
    data = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]
    assert data["status"] == "failed"
    assert data["recovery"]["action"] == "rerun"
    assert after.failure["message"] in data["recovery"]["reason"]


async def test_a_stage_inside_the_limit_is_left_running(api):
    harness, _, _, _, run, _ = api
    await started_minutes_ago(harness, run, 50)  # the default limit is 60

    await detect_lost_engine_runs(harness.app.state)

    assert (await latest_stage(harness, run)).status == "RUNNING"


@pytest.mark.parametrize(
    ("opened_ago", "closed_ago", "ends"),
    [
        (175, 10, False),  # 165 minutes at the gate: 15 minutes of work
        (175, 150, True),  # 25 minutes at the gate: 155 minutes of work
    ],
)
async def test_time_at_a_gate_does_not_count(api, opened_ago, closed_ago, ends):
    harness, _, _, _, run, _ = api
    await started_minutes_ago(harness, run, 180)
    await gate_between(harness, run, opened_ago, closed_ago)

    await detect_lost_engine_runs(harness.app.state)

    after = await latest_stage(harness, run)
    assert (after.finish_asked_at is not None) is ends


async def test_a_quiet_stage_at_a_gate_is_asked_only_within_the_sample(api, monkeypatch):
    harness, _, _, _, run, _ = api
    await started_minutes_ago(harness, run, 30)  # quiet for longer than the stall time
    stage = await latest_stage(harness, run)

    asked = [candidate[0] for candidate in await _sweep_candidates(harness.app.state)]
    assert stage.id in asked  # positive control: the same stage without a gate is asked

    await gate_between(harness, run, 10, None)
    asked = [candidate[0] for candidate in await _sweep_candidates(harness.app.state)]
    assert stage.id in asked  # at a gate it is asked too, as one of the sampled stages

    monkeypatch.setattr("management.research.orchestrator.LOST_RUN_CHECKS_PER_SWEEP", 0)
    asked = [candidate[0] for candidate in await _sweep_candidates(harness.app.state)]
    assert stage.id not in asked  # not in the always-asked quiet group


async def test_a_stage_at_a_gate_whose_engine_lost_the_run_is_marked_lost(api):
    harness, _, _, _, run, fakes = api
    stage = await latest_stage(harness, run)
    await gate_between(harness, run, 10, None)
    fakes["hypothesis"].forget(stage.engine_run_id)

    await detect_lost_engine_runs(harness.app.state)

    assert "stage.healing" in await event_types(harness, run)


async def test_a_quiet_stage_at_a_gate_gets_no_stall_record(api):
    harness, _, _, _, run, _ = api
    await started_minutes_ago(harness, run, 30)
    await gate_between(harness, run, 20, None)

    await detect_lost_engine_runs(harness.app.state)
    assert "stage.stalled" not in await event_types(harness, run)

    # Positive control: the same quiet stage without the gate is recorded as stalled.
    stage = await latest_stage(harness, run)
    async with harness.factory() as db:
        await db.execute(
            update(StageRun).where(StageRun.id == stage.id).values(waiting_input=False)
        )
        await db.commit()
    await started_minutes_ago(harness, run, 30)
    await detect_lost_engine_runs(harness.app.state)
    assert "stage.stalled" in await event_types(harness, run)
