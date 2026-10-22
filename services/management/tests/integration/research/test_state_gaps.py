"""State-machine gaps found by reading the Platform: each test asserts the CORRECT behaviour.

A failing test here is a reproduced defect. Case ids (G3..G8, E9..E12) are the audit's.
"""

import contextlib
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest
from logos_contract import Phase
from sqlalchemy import select

from management.research.engines.client import EngineRejected
from management.research.models import PiConsultation, ResearchRun, StageRun
from management.research.orchestrator import (
    detect_lost_engine_runs,
    restart_unreached_stages,
    resume_interrupted_runs,
)
from management.research.pi.service import STAGE_REVIEW_TIMEOUT, sweep
from tests.helpers.identity import mutation_headers
from tests.helpers.pi_env import CHARTER, pi_env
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


# --- G3: abandon -----------------------------------------------------------------------------


async def test_g3a_abandon_tells_the_engine_to_cancel(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    abandoned = await client.post(run_url(project, run, "/abandon"), headers=csrf(session))
    assert abandoned.status_code == 200, abandoned.text
    assert (await run_row(harness, run)).status == "failed"
    phase = fakes["hypothesis"].states[stage.engine_run_id].phase
    assert phase == Phase.cancelled, f"engine run still {phase} after the run was abandoned"


@pytest.mark.parametrize("late", ["drafting", "published"])
async def test_g3b_a_late_engine_event_does_not_revive_an_abandoned_run(api, late):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    abandoned = await client.post(run_url(project, run, "/abandon"), headers=csrf(session))
    assert abandoned.status_code == 200, abandoned.text

    fake = fakes["hypothesis"]
    with contextlib.suppress(httpx.HTTPStatusError):  # a closed stage may refuse the artifact
        if late == "drafting":
            await fake.to_phase(stage.engine_run_id, Phase.drafting)
        else:
            await fake.publish(stage.engine_run_id)

    after = await run_row(harness, run)
    assert after.status == "failed", f"abandoned run is {after.status!r} after a late {late} event"
    assert after.finished_at is not None


# --- G4: a terminal event the Platform never received ----------------------------------------


@pytest.mark.parametrize("ended", ["failed", "cancelled"])
async def test_g4_engine_run_ended_without_its_event_fails_the_stage(api, ended):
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


async def test_g4_engine_run_published_without_its_event_completes_the_stage(api):
    """The artifact reached the Platform; only `run.published` was lost. The stage must not stay
    RUNNING forever. COMPLETED is the right outcome (the work is done; FAILED would redo it)."""
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    fake = fakes["hypothesis"]
    fake._closed.add(stage.engine_run_id)
    await fake.publish(stage.engine_run_id)
    assert fake.states[stage.engine_run_id].phase == "published"

    await detect_lost_engine_runs(harness.app.state)

    after = await stage_row(harness, run)
    assert after.status == "COMPLETED", f"engine run published but the stage is {after.status}"


# --- G5: a stopped run -----------------------------------------------------------------------


async def test_g5_the_project_can_start_a_new_run_after_a_stop(api):
    _, client, session, project, run, _ = api
    stopped = await client.post(run_url(project, run, "/stop"), json={}, headers=csrf(session))
    assert stopped.status_code == 200, stopped.text
    started = await start_run(client, session, project)
    assert started.status_code == 201, started.text


# --- G6: a stage whose engine stays unreachable ----------------------------------------------


async def test_g6_a_stage_unreached_for_days_ends_failed_with_a_code(api):
    harness, _, _, _, run, fakes = api
    stage = await stage_row(harness, run)
    await harness.engines.get("hypothesis").capabilities()  # warm the cache
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.status, row.engine_run_id, row.phase = "PENDING", None, None
        row.engine_unreachable_since = datetime.now(UTC) - timedelta(days=3)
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


# --- G7: an engine restart while a gate is open ----------------------------------------------


async def _open_gate(harness, run, fake):
    stage = await stage_row(harness, run)
    gate = await fake.open_question_gate(
        stage.engine_run_id, step_key="work", options=["a", "b"], default="a"
    )
    assert (await run_row(harness, run)).status == "awaiting_review"
    return stage, gate


async def test_g7_answering_a_gate_that_the_restarted_engine_cannot_continue_is_resumed(api):
    """The real engine (manager.py:258-268) emits gate_closed, then paused/interrupted."""
    harness, client, session, project, run, fakes = api
    fake = fakes["hypothesis"]
    stage, gate = await _open_gate(harness, run, fake)

    emit = fake._emit

    async def emit_then_interrupt(engine_id, event_type, **kwargs):
        await emit(engine_id, event_type, **kwargs)
        if event_type == "run.gate_closed":
            await fake.interrupt(engine_id)

    fake._emit = emit_then_interrupt
    answered = await client.post(
        run_url(project, run, f"/stages/{stage.id}/gates/{gate.gate_id}"),
        json={"action": "answer", "option_id": "a"},
        headers=csrf(session),
    )
    assert answered.status_code == 200, answered.text

    assert len(fake.resumes) == 1, "the interrupted run was not resumed"
    assert (await run_row(harness, run)).status == "running"


async def test_g7_the_sweep_resumes_an_interrupted_run_that_had_an_open_gate(api):
    harness, _, _, _, run, fakes = api
    fake = fakes["hypothesis"]
    stage, _ = await _open_gate(harness, run, fake)
    fake.set_unreachable(True)  # the immediate resume cannot reach the engine
    await fake.interrupt(stage.engine_run_id)
    fake.set_unreachable(False)
    assert fake.resumes == []

    await resume_interrupted_runs(harness.app.state)

    assert len(fake.resumes) == 1, "run stays paused: nothing resumes it"
    assert (await run_row(harness, run)).status != "paused"


# --- G8: a charter consultation the PI never answers -----------------------------------------


async def _age(env, request, minutes):
    async with env.harness.factory() as db:
        row = await db.get(PiConsultation, UUID(request.consultation_id))
        row.created_at = datetime.now(UTC) - timedelta(minutes=minutes)
        await db.commit()


async def test_g8_auto_charter_that_the_pi_never_answers_is_timed_out(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        request = env.pi.of_kind("charter")[0]
        await _age(env, request, STAGE_REVIEW_TIMEOUT.total_seconds() / 60 + 1)
        await sweep(env.harness.app.state)
        row = await env.consultation(request)
        assert row.status == "failed" and row.failure["code"] == "pi_timeout"


async def test_g8_light_charter_that_the_pi_never_answers_leaves_the_researcher_an_exit(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        await _age(env, request, STAGE_REVIEW_TIMEOUT.total_seconds() / 60 + 1)
        await sweep(env.harness.app.state)
        assert env.fakes["hypothesis"].requests == []  # still waiting for a charter
        written = await env.client.put(
            env.url("/pi/charter"), json={"charter": CHARTER}, headers=env.csrf()
        )
        assert written.status_code == 200, written.text
        assert len(env.fakes["hypothesis"].requests) == 1


# --- E9, E11: stop when the engine cannot take the cancel --------------------------------------


async def test_e9_stop_works_when_the_engine_lost_the_run(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    fakes["hypothesis"].forget(stage.engine_run_id)
    try:
        stopped = await client.post(run_url(project, run, "/stop"), json={}, headers=csrf(session))
    except Exception as exc:  # noqa: BLE001 - an unhandled error is the defect
        pytest.fail(f"stop raised {exc!r}")
    assert stopped.status_code == 200, f"{stopped.status_code} {stopped.text}"
    assert (await run_row(harness, run)).status == "stopped"


async def test_e11_stop_works_when_the_engine_run_already_ended(api, monkeypatch):
    """A real engine answers 409 RUN_CLOSED to a cancel of a failed or published run
    (runtime/manager.py:329-330): the case of a lost terminal event (G4)."""
    harness, client, session, project, run, _ = api

    async def closed(engine_run_id):
        raise EngineRejected(409, "RUN_CLOSED", "the run has ended")

    monkeypatch.setattr(harness.engines.get("hypothesis"), "cancel", closed)
    try:
        stopped = await client.post(run_url(project, run, "/stop"), json={}, headers=csrf(session))
    except Exception as exc:  # noqa: BLE001 - an unhandled error is the defect
        pytest.fail(f"stop raised {exc!r}")
    assert stopped.status_code == 200, f"{stopped.status_code} {stopped.text}"
    assert (await run_row(harness, run)).status == "stopped"


# --- E12: a run that stopped on budget blocks the project ------------------------------------


async def test_e12_a_budget_exceeded_run_blocks_the_project_but_can_be_ended(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=4_000_000)
    assert (await run_row(harness, run)).status == "budget_exceeded"
    blocked = await start_run(client, session, project)
    assert blocked.status_code == 409  # the project has an active run

    ended = await client.post(run_url(project, run, "/abandon"), headers=csrf(session))
    if ended.status_code >= 300:  # abandon refuses: stop must be the way out
        ended = await client.post(run_url(project, run, "/stop"), json={}, headers=csrf(session))
    assert ended.status_code == 200, f"{ended.status_code} {ended.text}"
    assert (await start_run(client, session, project)).status_code == 201
