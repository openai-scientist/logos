"""A run that reaches its writing stage the way a researcher's does: a table is uploaded, then
the dataset, hypothesis, experiment design and execution stages are each approved and accepted
on fake engines, the last one handing writing the result package of the student-dropout study."""

from pathlib import Path
from uuid import UUID

import httpx
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import StageRun
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.integration.research.test_research_package import (
    FLOW_ENGINES,
    FLOW_PIPELINES,
    RESEARCH,
    _flow_fakes,
)

ERP = Path(__file__).parents[1] / "fixtures" / "experiment_result_dropout.json"
ENGINES = FLOW_ENGINES
PIPELINES = FLOW_PIPELINES
PIPELINE = "dataset_first"


def install(h, writing):
    """Fake engines of the four research stages and ``writing``, set on the harness. Execution
    hands on the dropout study's result package."""
    fakes = _flow_fakes(h)
    fakes["writing"] = writing
    fakes["execution"].extra_artifacts = [(PLATFORM_EXPERIMENT_RESULT, ERP.read_bytes())]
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
    h.app.state.engines = registry
    h.engines = registry
    return fakes


async def _accept(h, client, headers, url, fake, key, run_id):
    async with h.factory() as db:
        row = await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
            .limit(1)
        )
    await fake.open_review_gate(row.engine_run_id)
    run = (await client.get(url)).json()["data"]
    gate = run["current_stage"]["open_gate"]["gate_id"]
    approved = await client.post(
        f"{url}/stages/{row.id}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    accepted = await client.post(f"{url}/stages/{row.id}/accept", json=body, headers=headers)
    assert accepted.status_code == 200, accepted.text


async def start_writing(h, client, session, project, fakes) -> dict:
    """A run in ``project`` taken through Execution, so its writing stage is the next to start."""
    headers = mutation_headers(session["csrf_token"])
    upload = await upload_dataset(client, session, project["id"])
    version = upload.json()["data"]["latest_version"]
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "pipeline": PIPELINE,
            "domains": ["education"],
            "dataset_version_id": version["id"],
            "problem": "Does study time affect exam performance?",
            "intent": {"kind": "test", "text": "Check whether study time explains scores"},
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    run = response.json()["data"]
    url = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    for key in RESEARCH:
        await _accept(h, client, headers, url, fakes[key], key, run["id"])
    return run
