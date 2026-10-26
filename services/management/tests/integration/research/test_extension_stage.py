"""Extension check, Platform side: a new stage joins a pipeline by settings only.

The stage `extension_demo` is added to ENGINES and PIPELINES inside this test. No Platform source
file names it. The engine side is packages/engine/tests/test_extension.py.
"""

from uuid import UUID

import httpx
import pytest
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.identity.bootstrap_admin import bootstrap_admin
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import StageRun
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

NEW = "extension_demo"
SETTINGS_URL = f"/api/v1/admin/engines/{NEW}/settings"
SCHEMA = {
    "type": "object",
    "properties": {
        "review_prefix": {"type": "string", "default": "REVIEW"},
        "max_points": {"type": "integer", "exclusiveMinimum": 0, "default": 2},
    },
}
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"}
    for key in ("hypothesis", NEW)
}
PIPELINES = {
    "default": [
        {"stage_key": "hypothesis", "engine": "hypothesis"},
        {"stage_key": NEW, "engine": NEW},
    ]
}


@pytest.fixture
async def env(tmp_path):
    async with open_harness(
        tmp_path,
        engines=ENGINES,
        pipelines=PIPELINES,
        default_pipeline="default",
        dataset_pipeline="default",
    ) as harness:
        fakes = {
            "hypothesis": FakeEngine(
                engine_key="hypothesis",
                output_schema="hypothesis.hypotheses/v2",
                auto_revision=False,
                callback_transport=harness.transport,
            ),
            NEW: FakeEngine(
                engine_key=NEW,
                stage_keys=[NEW],
                input_schemas=["hypothesis.hypotheses/v2"],
                output_schema=f"{NEW}.draft/v1",
                settings_schema=SCHEMA,
                callback_transport=harness.transport,
            ),
        }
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
            session = await login(harness, client, uid="admin", email="admin@example.com")
            await bootstrap_admin(
                "admin@example.com", settings=harness.settings, session_factory=harness.factory
            )
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            yield harness, client, mutation_headers(session["csrf_token"]), project, fakes


async def _stage(harness, run_id, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun).where(
                StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key
            )
        )


async def test_admin_api_shows_the_schema_of_the_new_engine(env):
    _, client, headers, _, _ = env
    data = (await client.get(SETTINGS_URL)).json()["data"]
    assert data["schema"] == SCHEMA
    assert data["defaults"] == data["effective"] == {"review_prefix": "REVIEW", "max_points": 2}
    put = await client.put(SETTINGS_URL, json={"overrides": {"max_points": 5}}, headers=headers)
    assert put.status_code == 200 and put.json()["data"]["effective"]["max_points"] == 5
    bad = await client.put(SETTINGS_URL, json={"overrides": {"max_points": 0}}, headers=headers)
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "INVALID_SETTINGS"


async def test_run_passes_through_the_new_stage_gate_and_ends(env):
    harness, client, headers, project, fakes = env
    await client.put(SETTINGS_URL, json={"overrides": {"max_points": 5}}, headers=headers)
    started = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
        },
        headers=headers,
    )
    assert started.status_code == 201, started.text
    run = started.json()["data"]
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"

    async def finish_stage(body):
        current = (await client.get(base)).json()["data"]["current_stage"]
        stage_url = f"{base}/stages/{current['stage_run_id']}"
        gate = current["open_gate"]["gate_id"]
        approved = await client.post(
            f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
        )
        assert approved.status_code == 200, approved.text
        accepted = await client.post(f"{stage_url}/accept", json=body, headers=headers)
        assert accepted.status_code == 200, accepted.text

    async def open_gate(key):
        async with harness.factory() as db:
            stage = await db.scalar(select(StageRun).order_by(StageRun.created_at.desc()))
        assert stage.stage_key == key
        await fakes[key].open_review_gate(stage.engine_run_id)

    await open_gate("hypothesis")
    await finish_stage({"selection": {"hypothesis_ids": ["H1"]}})

    # The Platform started the new stage on its own, with the merged settings, and nothing else.
    assert len(fakes[NEW].requests) == 1
    request = fakes[NEW].requests[0]
    assert request.stage_key == NEW
    assert request.settings == {"review_prefix": "REVIEW", "max_points": 5}
    await open_gate(NEW)
    await finish_stage({})

    stage = await _stage(harness, run["id"], NEW)
    assert stage.status == "ACCEPTED"
    done = (await client.get(base)).json()["data"]
    assert done["status"] == "completed"
