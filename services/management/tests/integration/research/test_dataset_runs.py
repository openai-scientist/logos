"""A run with a dataset: the dataset pipeline, the file as first input, earlier-stage inputs."""

from uuid import UUID

import httpx
import pytest
from logos_contract import PLATFORM_DATASET
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.orchestrator import first_stage_inputs
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

PROFILE = "dataset.profile/v1"
HYPOTHESES = "hypothesis.hypotheses/v1"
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
PLACEHOLDER = "Research questions the dataset Exam scores can answer"


def _fakes(harness):
    # The experiment-design stage declares schemas of both earlier stages, and REVIEW_FINDINGS,
    # which every stage of the fakes publishes.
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


async def _start(client, session, project, **body):
    return await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={"domains": ["education"], **body},
        headers=_headers(session),
    )


async def _stage_row(harness, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun).where(StageRun.stage_key == key).order_by(StageRun.created_at.desc())
        )


async def _finish_stage(harness, client, session, project, run, fakes, key):
    """Open the review gate of stage `key`, approve it and accept the stage."""
    stage = await _stage_row(harness, key)
    await fakes[key].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=_headers(session)
    )
    assert approved.status_code == 200, approved.text
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    accepted = await client.post(f"{stage_url}/accept", json=body, headers=_headers(session))
    assert accepted.status_code == 200, accepted.text


async def test_a_dataset_run_without_text_uses_the_dataset_pipeline(env):
    harness, client, session, project, version, fakes = env
    response = await _start(client, session, project, dataset_version_id=version["id"])
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["topic"] == PLACEHOLDER
    assert data["pipeline_key"] == "dataset_first"
    assert data["current_stage"]["engine_key"] == "dataset"
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(data["id"]))
        assert run.objective is None
        assert str(run.dataset_version_id) == version["id"]
    request = fakes["dataset"].requests[0]
    (artifact,) = request.inputs.artifacts
    assert artifact.schema_id == PLATFORM_DATASET and artifact.primary
    assert artifact.sha256 == version["sha256"]
    assert artifact.download_url.endswith(f"/internal/engines/dataset/datasets/{version['id']}")
    assert request.inputs.params["objective"] is None
    dataset = request.inputs.params["dataset"]
    assert dataset["dataset_version_id"] == version["id"] and dataset["name"] == "Exam scores"
    assert dataset["row_count"] == 2 and dataset["source_type"] == "upload"


async def test_the_text_of_a_dataset_run_is_its_objective(env):
    harness, client, session, project, version, fakes = env
    text = "Does the school explain exam scores?"
    response = await _start(
        client, session, project, dataset_version_id=version["id"], topic=f"  {text}  "
    )
    assert response.status_code == 201, response.text
    assert response.json()["data"]["topic"] == text
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(response.json()["data"]["id"]))
        assert run.objective == text
        inputs = await first_stage_inputs(db, harness.app.state, run)
    assert inputs.params["objective"] == text
    assert fakes["dataset"].requests[0].inputs.params["objective"] == text


async def test_a_run_without_a_dataset_keeps_its_inputs(env):
    harness, client, session, project, _, fakes = env
    response = await _start(client, session, project, topic="Compare two retrieval methods")
    assert response.status_code == 201, response.text
    assert response.json()["data"]["pipeline_key"] == "default"
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(response.json()["data"]["id"]))
        assert run.objective is None and run.dataset_version_id is None
        inputs = await first_stage_inputs(db, harness.app.state, run)
    assert inputs.params == {"topic": "Compare two retrieval methods", "domains": ["education"]}
    assert inputs.artifacts == []
    assert fakes["hypothesis"].requests[0].inputs.artifacts == []


async def test_a_short_topic_is_refused_with_or_without_a_dataset(env):
    _, client, session, project, version, _ = env
    short = {"topic": "too short"}
    assert (await _start(client, session, project, **short)).status_code == 422
    with_dataset = await _start(client, session, project, dataset_version_id=version["id"], **short)
    assert with_dataset.status_code == 422


async def test_no_topic_and_no_dataset_is_refused(env):
    _, client, session, project, _, _ = env
    assert (await _start(client, session, project)).status_code == 422


async def test_a_version_of_another_project_is_not_found(env):
    _, client, session, project, _, _ = env
    other = await create_project(client, session, name="Other project")
    foreign = (await upload_dataset(client, session, other["id"], name="Foreign")).json()["data"]
    response = await _start(
        client, session, project, dataset_version_id=foreign["latest_version"]["id"]
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_a_missing_dataset_pipeline_is_refused(tmp_path):
    async with open_harness(
        tmp_path, engines=ENGINES, pipelines={"default": PIPELINES["default"]}
    ) as harness:
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            response = await _start(client, session, project, dataset_version_id=version["id"])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "PIPELINE_NOT_FOUND"


async def test_later_stages_get_the_artifacts_of_all_earlier_stages(env):
    harness, client, session, project, version, fakes = env
    started = await _start(client, session, project, dataset_version_id=version["id"])
    run = started.json()["data"]
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    # Stage 2 gets stage 1's primary and the dataset.
    (second,) = fakes["hypothesis"].requests
    assert [(a.schema_id, a.primary) for a in second.inputs.artifacts] == [
        (PROFILE, True),
        (PLATFORM_DATASET, False),
    ]
    dataset_ref = second.inputs.artifacts[1]
    assert dataset_ref.download_url.endswith(
        f"/internal/engines/hypothesis/datasets/{version['id']}"
    )

    await _finish_stage(harness, client, session, project, run, fakes, "hypothesis")
    (third,) = fakes["experiment_design"].requests
    refs = {a.schema_id: a for a in third.inputs.artifacts}
    assert len(refs) == len(third.inputs.artifacts)  # one artifact per schema
    assert [a.schema_id for a in third.inputs.artifacts if a.primary] == [HYPOTHESES]
    assert set(refs) == {HYPOTHESES, PROFILE, REVIEW_FINDINGS, PLATFORM_DATASET}

    async with harness.factory() as db:
        rows = {
            row.stage_key: row for row in await db.scalars(select(StageRun))
        }  # one run per stage
        by_stage = {
            key: {
                a.schema_id: a
                for a in await db.scalars(
                    select(RunArtifact).where(RunArtifact.stage_run_id == row.id)
                )
            }
            for key, row in rows.items()
        }
    # The profile comes from stage 1, the review findings from the nearest stage, stage 2.
    assert refs[PROFILE].artifact_id == str(by_stage["dataset"][PROFILE].id)
    assert refs[REVIEW_FINDINGS].artifact_id == str(by_stage["hypothesis"][REVIEW_FINDINGS].id)
    assert by_stage["dataset"][REVIEW_FINDINGS].id != by_stage["hypothesis"][REVIEW_FINDINGS].id
    assert refs[PLATFORM_DATASET].artifact_id == version["id"]
    assert not refs[PROFILE].primary and not refs[PLATFORM_DATASET].primary


async def test_a_rerun_of_the_first_stage_keeps_the_dataset(env):
    harness, client, session, project, version, fakes = env
    run = (await _start(client, session, project, dataset_version_id=version["id"])).json()["data"]
    stage = await _stage_row(harness, "dataset")
    await fakes["dataset"].fail(stage.engine_run_id, "internal_error", "Failed")
    rerun = await client.post(
        f"{PROJECTS}/{project['id']}/runs/{run['id']}/stages/{stage.id}/rerun",
        json={},
        headers=_headers(session),
    )
    assert rerun.status_code == 200, rerun.text
    first, second = fakes["dataset"].requests
    assert second.inputs == first.inputs
    assert [(a.schema_id, a.primary) for a in second.inputs.artifacts] == [(PLATFORM_DATASET, True)]
    assert second.inputs.params["dataset"]["dataset_version_id"] == version["id"]


async def test_a_dataset_run_needs_no_domains(env):
    harness, client, session, project, version, fakes = env
    for body in ({"domains": []}, {}):
        response = await client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={"dataset_version_id": version["id"], **body},
            headers=_headers(session),
        )
        assert response.status_code == 201, response.text
        await client.post(
            f"{PROJECTS}/{project['id']}/runs/{response.json()['data']['id']}/stop",
            headers=_headers(session),
        )


async def test_a_run_without_dataset_still_needs_a_domain(env):
    _, client, session, project, _, _ = env
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={"topic": "Does the school explain exam scores?", "domains": []},
        headers=_headers(session),
    )
    assert response.status_code == 422
