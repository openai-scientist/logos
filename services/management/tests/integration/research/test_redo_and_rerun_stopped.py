"""Redo an accepted stage (also after the run completed) and rerun a stopped stage."""

from uuid import UUID

import httpx
import pytest
from logos_contract import PLATFORM_DATASET
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import ResearchRun, StageRun
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

PROFILE = "dataset.profile/v1"
HYPOTHESES = "hypothesis.hypotheses/v2"
PLAN = "experiment_design.exp_plan/v1"
KEYS = ("dataset", "hypothesis", "experiment_design")
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"} for key in KEYS
}
PIPELINES = {
    "default": [
        {"stage_key": "hypothesis", "engine": "hypothesis"},
        {"stage_key": "experiment_design", "engine": "experiment_design"},
    ],
    "dataset_first": [{"stage_key": key, "engine": key} for key in KEYS],
}


def _fakes(harness):
    return {
        "dataset": FakeEngine(
            engine_key="dataset",
            stage_keys=["dataset"],
            output_schema=PROFILE,
            callback_transport=harness.transport,
        ),
        "hypothesis": FakeEngine(
            engine_key="hypothesis",
            output_schema=HYPOTHESES,
            input_schemas=[PROFILE, PLATFORM_DATASET],
            auto_revision=False,
            callback_transport=harness.transport,
        ),
        "experiment_design": FakeEngine(
            engine_key="experiment_design",
            stage_keys=["experiment_design"],
            output_schema=PLAN,
            input_schemas=[HYPOTHESES, PROFILE, REVIEW_FINDINGS, PLATFORM_DATASET],
            callback_transport=harness.transport,
        ),
    }


@pytest.fixture
async def env(tmp_path):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES) as harness:
        fakes = _fakes(harness)
        registry = EngineRegistry(
            {
                key: EngineClient(
                    key,
                    EngineSettings(**ENGINES[key]),
                    transport=httpx.ASGITransport(app=fake.app),
                )
                for key, fake in fakes.items()
            }
        )
        harness.app.state.engines = registry
        harness.engines = registry
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            yield harness, client, session, project, version, fakes


def _headers(session):
    return mutation_headers(session["csrf_token"])


def _base(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def _start(client, session, project, version):
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "domains": ["education"],
            "dataset_version_id": version["id"],
            "intent": {"kind": "explore_dataset", "text": "Find the questions the data can answer"},
        },
        headers=_headers(session),
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def _stage_row(harness, run, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run["id"]), StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
        )


async def _finish_stage(harness, client, session, project, run, fakes, key):
    """Open the review gate of the newest `key` stage, approve it and accept it."""
    stage = await _stage_row(harness, run, key)
    await fakes[key].open_review_gate(stage.engine_run_id)
    current = (await client.get(_base(project, run))).json()["data"]["current_stage"]
    stage_url = _base(project, run, f"/stages/{current['stage_run_id']}")
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=_headers(session)
    )
    assert approved.status_code == 200, approved.text
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    accepted = await client.post(f"{stage_url}/accept", json=body, headers=_headers(session))
    assert accepted.status_code == 200, accepted.text


async def _complete(harness, client, session, project, run, fakes):
    for key in KEYS:
        await _finish_stage(harness, client, session, project, run, fakes, key)


async def _run_data(client, project, run):
    return (await client.get(_base(project, run))).json()["data"]


async def _send_back(client, session, project, run, stage, target):
    return await client.post(
        _base(project, run, f"/stages/{stage.id}/send-back"),
        json={"target_stage_key": target, "note": "redo"},
        headers=_headers(session),
    )


def _calls(fakes):
    return {key: len(fake.requests) for key, fake in fakes.items()}


async def test_redo_the_last_stage_after_the_run_completed(env):
    harness, client, session, project, version, fakes = env
    run = await _start(client, session, project, version)
    await _complete(harness, client, session, project, run, fakes)
    assert (await _run_data(client, project, run))["status"] == "completed"
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 1, "experiment_design": 1}

    stage = await _stage_row(harness, run, "experiment_design")
    sent = await _send_back(client, session, project, run, stage, "experiment_design")
    assert sent.status_code == 200, sent.text
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 1, "experiment_design": 2}
    reopened = await _run_data(client, project, run)
    assert reopened["status"] != "completed" and reopened["finished_at"] is None

    await _finish_stage(harness, client, session, project, run, fakes, "experiment_design")
    final = await _run_data(client, project, run)
    assert final["status"] == "completed" and final["iteration"] == 2
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 1, "experiment_design": 2}


async def test_redo_an_earlier_stage_after_the_run_completed(env):
    harness, client, session, project, version, fakes = env
    run = await _start(client, session, project, version)
    await _complete(harness, client, session, project, run, fakes)

    stage = await _stage_row(harness, run, "hypothesis")
    sent = await _send_back(client, session, project, run, stage, "hypothesis")
    assert sent.status_code == 200, sent.text
    await _finish_stage(harness, client, session, project, run, fakes, "hypothesis")
    await _finish_stage(harness, client, session, project, run, fakes, "experiment_design")
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 2, "experiment_design": 2}
    assert (await _run_data(client, project, run))["status"] == "completed"


async def test_accepted_stage_with_a_later_stage_running_is_refused(env):
    harness, client, session, project, version, fakes = env
    run = await _start(client, session, project, version)
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")
    await _finish_stage(harness, client, session, project, run, fakes, "hypothesis")
    assert (await _stage_row(harness, run, "experiment_design")).status == "RUNNING"

    stage = await _stage_row(harness, run, "hypothesis")
    sent = await _send_back(client, session, project, run, stage, "hypothesis")
    assert sent.status_code == 409
    assert sent.json()["error"]["code"] == "STAGE_STATE_CONFLICT"
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 1, "experiment_design": 1}


async def test_redo_with_another_active_run_in_the_project_is_refused(env):
    harness, client, session, project, version, fakes = env
    run = await _start(client, session, project, version)
    await _complete(harness, client, session, project, run, fakes)
    await _start(client, session, project, version)

    stage = await _stage_row(harness, run, "experiment_design")
    sent = await _send_back(client, session, project, run, stage, "experiment_design")
    assert sent.status_code == 409
    assert sent.json()["error"]["code"] == "PROJECT_HAS_ACTIVE_RUN"
    async with harness.factory() as db:
        first = await db.get(ResearchRun, stage.research_run_id)
        assert first.status == "completed" and first.iteration == 1


async def test_rerun_a_stopped_stage_reaches_the_last_stage(env):
    harness, client, session, project, version, fakes = env
    run = await _start(client, session, project, version)
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")
    stopped = await client.post(_base(project, run, "/stop"), json={}, headers=_headers(session))
    assert stopped.status_code == 200, stopped.text
    stage = await _stage_row(harness, run, "hypothesis")
    assert stage.status == "STOPPED"
    assert (await _run_data(client, project, run))["status"] == "stopped"

    rerun = await client.post(
        _base(project, run, f"/stages/{stage.id}/rerun"), json={}, headers=_headers(session)
    )
    assert rerun.status_code == 200, rerun.text
    assert (await _run_data(client, project, run))["status"] != "stopped"

    await _finish_stage(harness, client, session, project, run, fakes, "hypothesis")
    await _finish_stage(harness, client, session, project, run, fakes, "experiment_design")
    assert (await _run_data(client, project, run))["status"] == "completed"
    assert _calls(fakes) == {"dataset": 1, "hypothesis": 2, "experiment_design": 1}
