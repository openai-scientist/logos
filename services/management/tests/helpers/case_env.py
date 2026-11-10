"""Harness for research-case tests with the AI PI: the dataset pipeline (dataset, hypothesis,
experiment_design) on fake engines, a fake PI and a project with one dataset."""

from contextlib import asynccontextmanager

import httpx
from logos_contract import PLATFORM_DATASET
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import StageRun
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.fakes.pi import FakePI, pi_overrides
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login
from tests.helpers.pi_env import Env, decided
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
EXPLORE = {"kind": "explore_dataset", "text": "Find out which questions the data can answer"}
TEST_INTENT = {"kind": "test", "text": "Check whether the school explains exam scores"}
PROPOSED = "Does study time raise exam scores?"
CHARTER = {
    "objectives": ["Test the chosen question"],
    "success_criteria": ["An effect of 3 points"],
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


@asynccontextmanager
async def case_env(tmp_path, **settings):
    """An `Env` of the pi tests with a dataset: `env.version`, `env.start(...)`."""
    async with open_harness(
        tmp_path, engines=ENGINES, pipelines=PIPELINES, **pi_overrides(), **settings
    ) as harness:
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
        pi = FakePI(harness).install()
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            env = Env(
                harness=harness,
                client=client,
                session=session,
                project=project,
                fakes=fakes,
                pi=pi,
                run=None,
                version=version,
                tmp_path=tmp_path,
            )
            env.start = lambda *args, **body: start_run(env, *args, **body)
            yield env


async def start_run(env, mode="light", **body):
    """Start a run on the dataset; the default is an `explore_dataset` run."""
    body = {
        "domains": ["education"],
        "dataset_version_id": env.version["id"],
        "intent": EXPLORE,
        "interaction_mode": mode,
        **body,
    }
    response = await env.client.post(
        f"{PROJECTS}/{env.project['id']}/runs", json=body, headers=env.csrf()
    )
    assert response.status_code == 201, response.text
    env.run = response.json()["data"]
    return env.run


async def stage_row(env, key) -> StageRun:
    async with env.harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == env.run_id, StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
        )


async def complete_stage(env, key, *, findings=None):
    """Complete stage `key` on its fake engine and, in light mode, approve its review gate.
    Returns the stage run id."""
    stage = await stage_row(env, key)
    await env.fakes[key].open_review_gate(stage.engine_run_id, findings=findings)
    current = await env.current()
    if current["open_gate"]:  # auto mode publishes at once and opens none
        approved = await env.client.post(
            env.url(f"/stages/{current['stage_run_id']}/gates/{current['open_gate']['gate_id']}"),
            json={"action": "approve"},
            headers=env.csrf(),
        )
        assert approved.status_code == 200, approved.text
    return current["stage_run_id"]


async def accept(env, key, stage_run_id):
    """The researcher accepts the completed stage `key`."""
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    return await env.client.post(
        env.url(f"/stages/{stage_run_id}/accept"), json=body, headers=env.csrf()
    )


async def finish_stage(env, key, *, findings=None):
    """Complete stage `key` and accept it. Returns the accept response."""
    return await accept(env, key, await complete_stage(env, key, findings=findings))


async def case_of(env) -> dict:
    return (await env.client.get(env.url())).json()["data"]["case"]


async def answer_charter(env, charter=None, *, request=None, **fields):
    """The PI answers the newest charter request with `charter`; light mode leaves it to
    endorse. Returns the request."""
    request = request or env.pi.of_kind("charter")[-1]
    response = await env.pi.respond(
        request, decided(request, {"action": "charter", "charter": charter or CHARTER}, **fields)
    )
    assert response.status_code == 200, response.text
    return request
