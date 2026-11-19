"""A run with a dataset: the dataset pipeline, the file as first input, earlier-stage inputs, and
the research case that the dataset stage settles."""

from uuid import UUID

import httpx
import pytest
from logos_contract import PLATFORM_DATASET, Inputs
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.core.errors import APIError
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import ResearchRun, StageRun
from management.research.orchestrator import start_stage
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
TEST_INTENT = {"kind": "test", "text": "Check whether the school explains exam scores"}
EXPLORE = {"kind": "explore_dataset", "text": "Find out which questions the data can answer"}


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
    """Start a run; unless the body says otherwise it is a `test` run."""
    body = {"domains": ["education"], "intent": TEST_INTENT, **body}
    return await client.post(
        f"{PROJECTS}/{project['id']}/runs", json=body, headers=_headers(session)
    )


async def _stage_row(harness, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun).where(StageRun.stage_key == key).order_by(StageRun.created_at.desc())
        )


async def _approve(harness, client, session, project, run, fakes, key):
    """Open the review gate of stage `key` and approve it. Returns the stage's URL."""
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
    return stage_url


async def _finish_stage(harness, client, session, project, run, fakes, key):
    """Open the review gate of stage `key`, approve it and accept the stage."""
    stage_url = await _approve(harness, client, session, project, run, fakes, key)
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    accepted = await client.post(f"{stage_url}/accept", json=body, headers=_headers(session))
    assert accepted.status_code == 200, accepted.text


async def test_exploring_a_dataset_starts_the_dataset_stage_on_a_draft_case(env):
    harness, client, session, project, version, fakes = env
    response = await _start(
        client, session, project, dataset_version_id=version["id"], intent=EXPLORE
    )
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["title"] == "Explore dataset Exam scores"
    assert data["pipeline_key"] == "dataset_first"
    assert data["current_stage"]["engine_key"] == "dataset"
    assert data["case"]["status"] == "draft" and data["case"]["problem"] is None
    assert data["case"]["dataset_version_id"] == version["id"]
    request = fakes["dataset"].requests[0]
    (artifact,) = request.inputs.artifacts
    assert artifact.schema_id == PLATFORM_DATASET and artifact.primary
    assert artifact.sha256 == version["sha256"]
    assert artifact.download_url.endswith(f"/internal/engines/dataset/datasets/{version['id']}")
    assert set(request.inputs.params) == {"case", "dataset"}  # no topic, objective or domains
    assert request.inputs.params["case"] == data["case"]
    dataset = request.inputs.params["dataset"]
    assert dataset["dataset_version_id"] == version["id"] and dataset["name"] == "Exam scores"
    assert dataset["row_count"] == 2 and dataset["source_type"] == "upload"
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(data["id"]))
        assert str(run.dataset_version_id) == version["id"]
    stage = await _stage_row(harness, "dataset")
    assert stage.config_snapshot["inputs"]["params"]["case"] == data["case"]


async def test_a_run_that_imported_its_dataset_goes_on_to_the_next_stage(env):
    harness, client, session, project, _, fakes = env
    run = (await _start(client, session, project, problem="Compare two retrieval methods")).json()[
        "data"
    ]
    stage = await _stage_row(harness, "dataset")
    harness.app.state.public_download_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"a,b\n1,2\n3,4\n")
    )
    imported = await client.post(
        f"/api/v1/internal/engines/dataset/runs/{stage.id}/dataset-import",
        json={
            "source": "zenodo",
            "record_id": "7",
            "file_url": "https://zenodo.org/records/7/files/t.csv",
            "filename": "t.csv",
            "title": "A public table",
            "source_url": "https://zenodo.org/records/7",
            # Importing needs terms that allow it; this test is about what happens afterwards.
            "license": "CC-BY-4.0",
        },
        headers={"X-Service-Key": "test-service-key"},
    )
    assert imported.status_code == 200, imported.text
    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        assert str(row.dataset_version_id) == imported.json()["artifact_id"]

    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    assert (await _stage_row(harness, "hypothesis")) is not None
    (request,) = fakes["hypothesis"].requests
    assert any(a.schema_id == PLATFORM_DATASET for a in request.inputs.artifacts)


async def test_the_create_run_errors_say_what_to_change(env):
    _, client, session, project, version, _ = env

    async def refused(**body):
        response = await _start(client, session, project, **body)
        assert response.status_code == 422, response.text
        return {"code": response.json()["error"]["code"], "message": response.json()["message"]}

    error = await refused()  # no problem, and the intent is not explore_dataset
    assert error["code"] == "CASE_PROBLEM_REQUIRED"
    assert "explore_dataset" in error["message"]
    error = await refused(problem="   ", dataset_version_id=version["id"])  # blank = none
    assert error["code"] == "CASE_PROBLEM_REQUIRED"
    error = await refused(intent=EXPLORE)  # exploring needs a dataset
    assert error["code"] == "CASE_DATASET_REQUIRED"
    error = await refused(intent=EXPLORE, domains=[])
    assert error["code"] == "CASE_DATASET_REQUIRED"  # said before the domain rule
    problem = "Compare two retrieval methods"
    for body in (
        {"problem": "too short"},
        {"problem": problem, "intent": {"kind": "test", "text": "short"}},
        {"problem": problem, "intent": {"kind": "guess", "text": "x" * 20}},
        {"problem": problem, "constraints": ["x" * 501]},
        {"problem": problem, "constraints": ["  "]},
        {"problem": problem, "references": [{"citation": "ab"}]},
        {"problem": problem, "topic": "the old field"},
        {"problem": problem, "domains": []},
    ):
        assert (await refused(**body))["code"] == "VALIDATION_ERROR", body
    no_intent = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={"problem": problem, "domains": ["ml"]},
        headers=_headers(session),
    )
    assert no_intent.status_code == 422
    assert no_intent.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_a_non_first_stage_cannot_start_on_a_draft_case(env):
    harness, client, session, project, version, fakes = env
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
    assert run["case"]["status"] == "draft"
    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        config = harness.app.state.settings.pipelines[row.pipeline_key][1]
        with pytest.raises(APIError) as refused:
            await start_stage(db, harness.app.state, row, config, inputs=Inputs())
    assert (refused.value.status_code, refused.value.code) == (409, "CASE_NOT_SETTLED")
    assert fakes["hypothesis"].requests == []
    async with harness.factory() as db:
        assert list(await db.scalars(select(StageRun.stage_key))) == ["dataset"]


async def test_a_version_of_another_project_is_not_found(env):
    _, client, session, project, _, _ = env
    other = await create_project(client, session, name="Other project")
    foreign = (await upload_dataset(client, session, other["id"], name="Foreign")).json()["data"]
    response = await _start(
        client,
        session,
        project,
        dataset_version_id=foreign["latest_version"]["id"],
        intent=EXPLORE,
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def _project_file(client, session, project, filename="codebook.pdf", content=b"%PDF-1.7 x"):
    uploaded = await client.post(
        f"{PROJECTS}/{project['id']}/files",
        files={"file": (filename, content)},
        headers=_headers(session),
    )
    assert uploaded.status_code == 201, uploaded.text
    return uploaded.json()["data"]


async def test_a_pdf_of_the_project_goes_to_the_dataset_stage_as_its_documentation(env):
    harness, client, session, project, version, fakes = env
    codebook = await _project_file(client, session, project)
    started = await _start(
        client,
        session,
        project,
        dataset_version_id=version["id"],
        documentation_file_ids=[codebook["id"]],
        intent=EXPLORE,
    )
    assert started.status_code == 201, started.text
    (request,) = fakes["dataset"].requests
    assert request.inputs.params["extra_sources"] == [
        {
            "artifact_id": codebook["id"],
            "role": "documentation",
            "filename": "codebook.pdf",
            "licence": None,
        }
    ]
    assert [(a.artifact_id, a.primary) for a in request.inputs.artifacts] == [
        (version["id"], True),
        (codebook["id"], False),
    ]
    ref = request.inputs.artifacts[1]
    assert ref.schema_id == PLATFORM_DATASET and ref.sha256 == codebook["sha256"]
    path = ref.download_url[ref.download_url.index("/api/v1/") :]
    assert path.endswith(f"/internal/engines/dataset/files/{codebook['id']}")
    key = {"X-Service-Key": "test-service-key"}
    downloaded = await client.get(path, headers=key)
    assert downloaded.status_code == 200 and downloaded.content == b"%PDF-1.7 x"

    other = await _project_file(client, session, project, filename="notes.pdf")
    unnamed = path.replace(codebook["id"], other["id"])
    assert (await client.get(unnamed, headers=key)).status_code == 404
    other_stage = path.replace("/dataset/files/", "/hypothesis/files/")
    assert (await client.get(other_stage, headers=key)).status_code == 404
