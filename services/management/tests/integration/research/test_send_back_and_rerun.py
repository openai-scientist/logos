from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.models import ResearchRun, RunEvent, StageDecision, StageRun
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


@pytest.fixture
async def api(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        async for state in _open(harness):
            yield state


async def _open(harness):
    fakes = install_fake_engines(harness)
    for fake in fakes.values():
        fake.scripted()
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        await seed_models(harness, session["user"]["id"])
        yield harness, client, session, project, fakes


def csrf(session):
    return mutation_headers(session["csrf_token"])


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def current(client, project, run):
    return (await client.get(run_url(project, run))).json()["data"]["current_stage"]


async def approve_and_accept(client, session, project, run):
    stage = await current(client, project, run)
    gate = stage["open_gate"]["gate_id"]
    base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
    approved = await client.post(
        f"{base}/gates/{gate}", json={"action": "approve"}, headers=csrf(session)
    )
    assert approved.status_code == 200, approved.text
    body = {"selection": {"hypothesis_ids": ["H1"]}} if stage["stage_key"] == "hypothesis" else {}
    accepted = await client.post(f"{base}/accept", json=body, headers=csrf(session))
    assert accepted.status_code == 200, accepted.text
    return stage


async def begin(client, session, project):
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=csrf(session),
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def experiment_design_completed(client, session, project):
    """Hypothesis accepted, experiment plan approved and left COMPLETED."""
    run = await begin(client, session, project)
    await approve_and_accept(client, session, project, run)
    stage = await current(client, project, run)
    assert stage["stage_key"] == "experiment_design"
    gate = stage["open_gate"]["gate_id"]
    base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
    approved = await client.post(
        f"{base}/gates/{gate}", json={"action": "approve"}, headers=csrf(session)
    )
    assert approved.status_code == 200, approved.text
    return run, stage, base


async def statuses(client, project, run):
    rows = (await client.get(run_url(project, run, "/stages"))).json()["data"]
    return [(r["stage_key"], r["iteration"], r["status"]) for r in rows]


async def test_send_back_creates_iteration_2(api):
    harness, client, session, project, fakes = api
    run, experiment_design, base = await experiment_design_completed(client, session, project)

    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "Too broad", "artifact_ids": []},
        headers=csrf(session),
    )
    assert response.status_code == 200, response.text
    assert response.json()["data"]["status"] == "SUPERSEDED"
    assert await statuses(client, project, run) == [
        ("hypothesis", 1, "SUPERSEDED"),
        ("experiment_design", 1, "SUPERSEDED"),
        ("hypothesis", 2, "RUNNING"),
    ]
    assert (await client.get(run_url(project, run))).json()["data"]["status"] == "awaiting_review"

    request = fakes["hypothesis"].requests[1]
    assert request.iteration == 2
    assert [(f.source_stage_key, f.note) for f in request.inputs.feedback] == [
        ("experiment_design", "Too broad")
    ]
    assert len(request.inputs.history) == 1 and request.inputs.history[0].primary
    assert request.inputs.params["case"]["problem"]["text"] == "Compare two retrieval methods"
    assert "topic" not in request.inputs.params
    assert request.inputs.prior_engine_run_id is None

    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "send_back"))
        assert decision.actor == "user" and decision.payload["target_stage_key"] == "hypothesis"
        new = await db.scalar(select(StageRun).where(StageRun.iteration == 2))
        assert new.origin_decision_id == decision.id
        assert (await db.scalar(select(ResearchRun))).iteration == 2
        types = (await db.scalars(select(RunEvent.type))).all()
        assert "iteration.started" in types

    await approve_and_accept(client, session, project, run)
    assert (
        len(fakes["experiment_design"].requests) == 2
        and fakes["experiment_design"].requests[1].iteration == 2
    )
    assert (await current(client, project, run))["stage_key"] == "experiment_design"


async def test_undeclared_edge_rejected(api):
    _, client, session, project, _ = api
    run, _, base = await experiment_design_completed(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "nowhere", "note": "x"},
        headers=csrf(session),
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "LOOP_BACK_NOT_DECLARED"
    assert (await current(client, project, run))["status"] == "COMPLETED"


async def test_rerun_after_failed(api):
    harness, client, session, project, fakes = api
    run = await begin(client, session, project)
    stage = await current(client, project, run)
    async with harness.factory() as db:
        row = await db.get(StageRun, UUID(stage["stage_run_id"]))
        engine_run_id = row.engine_run_id
    await fakes["hypothesis"].fail(engine_run_id, "internal_error", "Failed")
    assert (await current(client, project, run))["status"] == "FAILED"

    response = await client.post(
        run_url(project, run, f"/stages/{stage['stage_run_id']}/rerun"),
        json={"reason": "transient"},
        headers=csrf(session),
    )
    assert response.status_code == 200, response.text
    assert await statuses(client, project, run) == [
        ("hypothesis", 1, "FAILED"),
        ("hypothesis", 1, "RUNNING"),
    ]
    first, second = fakes["hypothesis"].requests
    assert second.inputs == first.inputs and second.iteration == first.iteration
    data = (await client.get(run_url(project, run))).json()["data"]
    assert data["status"] == "awaiting_review"
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "rerun"))
        assert decision.reason == "transient" and decision.actor == "user"

    again = await client.post(
        run_url(project, run, f"/stages/{stage['stage_run_id']}/rerun"),
        json={},
        headers=csrf(session),
    )
    assert again.status_code == 409


async def test_stop_cancels_engine(api):
    harness, client, session, project, fakes = api
    run = await begin(client, session, project)
    response = await client.post(
        run_url(project, run, "/stop"), json={"reason": "enough"}, headers=csrf(session)
    )
    assert response.status_code == 200, response.text
    assert (await current(client, project, run))["status"] == "STOPPED"
    assert (await client.get(run_url(project, run))).json()["data"]["status"] == "stopped"
    assert all(state.phase == "cancelled" for state in fakes["hypothesis"].states.values())
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "stop"))
        assert decision.reason == "enough"
    again = await client.post(run_url(project, run, "/stop"), json={}, headers=csrf(session))
    assert again.status_code == 409
