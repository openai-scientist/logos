"""A run with a dataset: the dataset pipeline, the file as first input, earlier-stage inputs, and
the research case that the dataset stage settles."""

import json
from uuid import UUID

import httpx
import pytest
from logos_contract import PLATFORM_DATASET, Inputs
from logos_contract.artifacts import DATASET_BRIEF
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.core.errors import APIError
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.orchestrator import first_stage_inputs, start_stage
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


async def _case_of(client, project, run):
    response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")
    return response.json()["data"]["case"]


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


async def test_the_problem_of_a_dataset_run_is_the_text_the_researcher_typed(env):
    harness, client, session, project, version, fakes = env
    text = "Does the school explain exam scores?"
    response = await _start(
        client, session, project, dataset_version_id=version["id"], problem=f"  {text}  "
    )
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["title"] == text
    assert data["case"]["problem"] == {"text": text, "source": "researcher"}
    assert data["case"]["status"] == "draft"  # the dataset stage may still refine it
    request = fakes["dataset"].requests[0]
    assert request.inputs.params["case"]["problem"]["text"] == text
    assert "objective" not in request.inputs.params
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(data["id"]))
        inputs = await first_stage_inputs(db, harness.app.state, run)
    assert set(inputs.params) == {"dataset"}  # `start_stage` adds the case


async def test_a_run_without_a_dataset_starts_its_dataset_stage_without_the_dataset(env):
    harness, client, session, project, _, fakes = env
    response = await _start(client, session, project, problem="Compare two retrieval methods")
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["pipeline_key"] == "dataset_first"
    assert data["current_stage"]["engine_key"] == "dataset"
    assert data["case"]["status"] == "settled" and data["case"]["version"] == 1
    assert data["case"]["domains"] == ["education"]
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(data["id"]))
        inputs = await first_stage_inputs(db, harness.app.state, run)
    assert inputs.params == {} and inputs.artifacts == []
    (request,) = fakes["dataset"].requests
    assert request.inputs.artifacts == []
    assert request.inputs.params == {"case": data["case"]}  # no topic, objective or domains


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


async def test_the_whole_case_reaches_the_stage(env):
    _, client, session, project, _, fakes = env
    response = await _start(
        client,
        session,
        project,
        problem="Compare two retrieval methods",
        context="The lab searches long reports.",
        constraints=["  Public data only  "],
        references=[{"citation": "10.1000/Example.1", "note": "Method A"}, {"citation": "A paper"}],
        domains=["ML", "ml", " retrieval "],
    )
    assert response.status_code == 201, response.text
    case = fakes["dataset"].requests[0].inputs.params["case"]
    assert case["context"] == "The lab searches long reports."
    assert case["constraints"] == ["Public data only"]
    assert case["references"] == [
        {"citation": "10.1000/Example.1", "note": "Method A"},
        {"citation": "A paper", "note": ""},
    ]
    assert case["domains"] == ["ML", "retrieval"]  # trimmed, one per name ignoring case
    assert case["intent"] == TEST_INTENT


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


async def test_accepting_the_dataset_stage_settles_a_proposed_problem(env):
    harness, client, session, project, version, fakes = env
    fakes["dataset"].brief_chosen = {
        "text": "Does study time raise exam scores?",
        "source": "proposed",
    }
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    current = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]
    case = current["case"]
    assert case["status"] == "settled"
    assert case["problem"] == {
        "text": "Does study time raise exam scores?",
        "source": "dataset_proposed",
    }
    assert case["version"] == run["case"]["version"] + 1
    assert current["title"] == "Does study time raise exam scores?"
    (second,) = fakes["hypothesis"].requests
    assert second.inputs.params["case"] == case  # the next stage sees the settled case
    assert "objective" not in second.inputs.params and "topic" not in second.inputs.params
    # The dataset stage itself ran on the draft; its snapshot says so.
    first = await _stage_row(harness, "dataset")
    assert first.config_snapshot["inputs"]["params"]["case"]["status"] == "draft"


async def test_a_refined_question_replaces_the_problem_the_researcher_typed(env):
    harness, client, session, project, version, fakes = env
    refined = "Does school size explain exam scores in year 9?"
    fakes["dataset"].brief_chosen = {"text": refined, "source": "researcher_refined"}
    run = (
        await _start(
            client,
            session,
            project,
            dataset_version_id=version["id"],
            intent=EXPLORE,
            problem="Does the school explain exam scores?",
        )
    ).json()["data"]
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    case = await _case_of(client, project, run)
    assert case["status"] == "settled"
    assert case["problem"] == {"text": refined, "source": "researcher"}
    assert case["intent"] == EXPLORE  # the researcher's intent is not touched
    assert fakes["hypothesis"].requests[0].inputs.params["case"] == case


async def test_test_intent_with_dataset_keeps_the_researcher_problem(env):
    harness, client, session, project, version, fakes = env
    text = "Does the school explain exam scores?"
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], problem=text)
    ).json()["data"]
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    case = await _case_of(client, project, run)  # the dataset stage published only the card
    assert case["status"] == "settled"
    assert case["problem"] == {"text": text, "source": "researcher"}
    assert case["version"] == run["case"]["version"] + 1
    assert fakes["hypothesis"].requests[0].inputs.params["case"] == case


async def test_explore_problem_comes_from_the_chosen_question(env):
    harness, client, session, project, version, fakes = env
    fakes["dataset"].brief_chosen = {"text": "Does sleep raise exam scores?", "source": "proposed"}
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
    await _finish_stage(harness, client, session, project, run, fakes, "dataset")

    case = await _case_of(client, project, run)
    assert case["problem"] == {
        "text": "Does sleep raise exam scores?",
        "source": "dataset_proposed",
    }


async def test_explore_without_a_chosen_question_answers_409(env):
    harness, client, session, project, version, fakes = env
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
    stage = await _stage_row(harness, "dataset")
    # A brief that lists questions but names none as chosen.
    brief = {
        "data_card_sha256": "0" * 64,
        "questions": [{"id": "Q1", "text": "Does sleep raise scores?", "variables": ["score"]}],
    }
    await fakes["dataset"]._upload(  # noqa: SLF001 - the fake's upload helper
        stage.engine_run_id, DATASET_BRIEF, json.dumps(brief).encode()
    )
    fakes["dataset"]._briefed.add(stage.engine_run_id)  # noqa: SLF001
    stage_url = await _approve(harness, client, session, project, run, fakes, "dataset")

    accepted = await client.post(f"{stage_url}/accept", json={}, headers=_headers(session))
    assert accepted.status_code == 409, accepted.text
    assert accepted.json()["error"]["code"] == "CASE_PROBLEM_MISSING"
    assert "Pick a question" in accepted.json()["message"]
    assert (await _stage_row(harness, "dataset")).status == "COMPLETED"
    assert (await _case_of(client, project, run))["status"] == "draft"


async def test_a_missing_brief_keeps_the_dataset_stage_completed(env):
    harness, client, session, project, version, fakes = env
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
    stage = await _stage_row(harness, "dataset")
    fakes["dataset"]._briefed.add(stage.engine_run_id)  # noqa: SLF001 - this engine writes no brief
    stage_url = await _approve(harness, client, session, project, run, fakes, "dataset")

    accepted = await client.post(f"{stage_url}/accept", json={}, headers=_headers(session))
    assert accepted.status_code == 409, accepted.text
    assert accepted.json()["error"]["code"] == "CASE_PROBLEM_MISSING"
    assert (await _stage_row(harness, "dataset")).status == "COMPLETED"
    assert (await _case_of(client, project, run))["status"] == "draft"
    assert fakes["hypothesis"].requests == []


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


async def test_a_missing_dataset_pipeline_is_refused(tmp_path):
    async with open_harness(
        tmp_path,
        engines=ENGINES,
        pipelines=PIPELINES,
        default_pipeline="default",
    ) as harness:
        harness.app.state.settings.dataset_pipeline = "missing"
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            response = await _start(
                client, session, project, dataset_version_id=version["id"], intent=EXPLORE
            )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "PIPELINE_NOT_FOUND"


async def test_later_stages_get_the_artifacts_of_all_earlier_stages(env):
    harness, client, session, project, version, fakes = env
    started = await _start(
        client, session, project, dataset_version_id=version["id"], intent=EXPLORE
    )
    assert started.status_code == 201, started.text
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
    # One settled case for the second and third stage alike.
    assert third.inputs.params["case"] == second.inputs.params["case"]
    assert third.inputs.params["case"]["status"] == "settled"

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


async def test_a_rerun_of_the_first_stage_keeps_the_dataset_and_the_case(env):
    harness, client, session, project, version, fakes = env
    run = (
        await _start(client, session, project, dataset_version_id=version["id"], intent=EXPLORE)
    ).json()["data"]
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
    assert second.inputs.params["case"] == run["case"]


async def test_a_dataset_run_needs_no_domains(env):
    harness, client, session, project, version, fakes = env
    for body in ({"domains": []}, {}):
        response = await client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={"dataset_version_id": version["id"], "intent": EXPLORE, **body},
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
        json={
            "problem": "Does the school explain exam scores?",
            "intent": TEST_INTENT,
            "domains": [],
        },
        headers=_headers(session),
    )
    assert response.status_code == 422


SECOND_CSV = b"student_id,school,exam_score\n7,A,64\n8,B,90\n9,B,77\n"


async def _second_version(client, session, project):
    uploaded = await upload_dataset(
        client, session, project["id"], name="Later year", content=SECOND_CSV, filename="later.csv"
    )
    return uploaded.json()["data"]["latest_version"]


async def test_a_run_without_a_validation_version_sends_no_extra_source(env):
    _, client, session, project, version, fakes = env
    started = await _start(
        client, session, project, dataset_version_id=version["id"], intent=EXPLORE
    )
    assert started.status_code == 201, started.text
    (request,) = fakes["dataset"].requests
    assert "extra_sources" not in request.inputs.params
    assert [a.artifact_id for a in request.inputs.artifacts] == [version["id"]]


async def test_a_validation_version_goes_to_the_dataset_stage_and_the_later_stages(env):
    harness, client, session, project, version, fakes = env
    second = await _second_version(client, session, project)
    started = await _start(
        client,
        session,
        project,
        dataset_version_id=version["id"],
        validation_dataset_version_id=second["id"],
        intent=EXPLORE,
    )
    assert started.status_code == 201, started.text
    run = started.json()["data"]
    (request,) = fakes["dataset"].requests
    assert [(a.artifact_id, a.primary) for a in request.inputs.artifacts] == [
        (version["id"], True),
        (second["id"], False),
    ]
    assert request.inputs.params["extra_sources"] == [
        {
            "artifact_id": second["id"],
            "role": "validation",
            "filename": "later.csv",
            "licence": None,
        }
    ]
    assert request.inputs.params["dataset"]["dataset_version_id"] == version["id"]

    await _finish_stage(harness, client, session, project, run, fakes, "dataset")
    (next_request,) = fakes["hypothesis"].requests
    files = [
        a.artifact_id for a in next_request.inputs.artifacts if a.schema_id == PLATFORM_DATASET
    ]
    assert files == [version["id"], second["id"]]
    assert "extra_sources" not in next_request.inputs.params


async def test_every_stage_downloads_the_validation_file_from_the_url_it_was_given(env):
    harness, client, session, project, version, fakes = env
    second = await _second_version(client, session, project)
    run = (
        await _start(
            client,
            session,
            project,
            dataset_version_id=version["id"],
            validation_dataset_version_id=second["id"],
            intent=EXPLORE,
        )
    ).json()["data"]

    async def downloaded(request):
        files = {}
        for ref in request.inputs.artifacts:
            if ref.schema_id == PLATFORM_DATASET:
                got = await client.get(
                    httpx.URL(ref.download_url).path, headers={"X-Service-Key": "test-service-key"}
                )
                assert got.status_code == 200, (ref.artifact_id, got.text)
                files[ref.artifact_id] = got.content
        return files

    for key in ("dataset", "hypothesis"):
        (request,) = fakes[key].requests
        files = await downloaded(request)
        assert set(files) == {version["id"], second["id"]}, key
        assert files[second["id"]] == SECOND_CSV, key
        if key == "dataset":
            await _finish_stage(harness, client, session, project, run, fakes, key)


async def test_a_rerun_and_a_rebuilt_first_stage_keep_the_validation_source(env):
    harness, client, session, project, version, fakes = env
    second = await _second_version(client, session, project)
    run = (
        await _start(
            client,
            session,
            project,
            dataset_version_id=version["id"],
            validation_dataset_version_id=second["id"],
            intent=EXPLORE,
        )
    ).json()["data"]
    stage = await _stage_row(harness, "dataset")
    await fakes["dataset"].fail(stage.engine_run_id, "internal_error", "Failed")
    rerun = await client.post(
        f"{PROJECTS}/{project['id']}/runs/{run['id']}/stages/{stage.id}/rerun",
        json={},
        headers=_headers(session),
    )
    assert rerun.status_code == 200, rerun.text
    first, again = fakes["dataset"].requests
    assert again.inputs == first.inputs
    assert again.inputs.params["extra_sources"][0]["artifact_id"] == second["id"]

    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        rebuilt = await first_stage_inputs(db, harness.app.state, row)
    assert rebuilt.params["extra_sources"] == first.inputs.params["extra_sources"]
    assert [a.artifact_id for a in rebuilt.artifacts] == [version["id"], second["id"]]


async def test_a_validation_version_that_cannot_be_used_is_refused_with_a_code(env):
    _, client, session, project, version, _ = env
    other = await create_project(client, session, name="Other project")
    foreign = (await upload_dataset(client, session, other["id"], name="Foreign")).json()["data"]
    second = await _second_version(client, session, project)

    async def refused(status, **body):
        response = await _start(client, session, project, **body)
        assert response.status_code == status, response.text
        return response.json()["error"]["code"], response.json()["message"]

    code, _ = await refused(
        404,
        dataset_version_id=version["id"],
        validation_dataset_version_id=foreign["latest_version"]["id"],
        intent=EXPLORE,
    )
    assert code == "NOT_FOUND"
    code, message = await refused(
        422,
        dataset_version_id=version["id"],
        validation_dataset_version_id=version["id"],
        intent=EXPLORE,
    )
    assert code == "VALIDATION_SOURCE_SAME_FILE"
    assert "another file" in message
    code, _ = await refused(
        422, validation_dataset_version_id=second["id"], problem="Does school explain scores?"
    )
    assert code == "VALIDATION_SOURCE_NEEDS_DATASET"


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


async def test_documentation_that_cannot_be_used_is_refused_with_a_code(env):
    _, client, session, project, version, _ = env
    other = await create_project(client, session, name="Other project")
    foreign = await _project_file(client, session, other)
    pdf = await _project_file(client, session, project)
    table = await _project_file(
        client, session, project, filename="codebook.csv", content=b"name,label\nage,Age\n"
    )

    async def refused(status, **body):
        response = await _start(client, session, project, **body)
        assert response.status_code == status, response.text
        return response.json()["error"]["code"], response.json()["message"]

    used = {"dataset_version_id": version["id"], "intent": EXPLORE}
    code, _ = await refused(404, documentation_file_ids=[foreign["id"]], **used)
    assert code == "NOT_FOUND"
    code, message = await refused(422, documentation_file_ids=[table["id"]], **used)
    assert code == "DOCUMENTATION_NOT_PDF"
    assert ".zip" in message
    code, _ = await refused(
        422, documentation_file_ids=[pdf["id"]], problem="Does school explain scores?"
    )
    assert code == "DOCUMENTATION_NEEDS_DATASET"


async def test_a_file_used_as_documentation_cannot_be_deleted(env):
    _, client, session, project, version, _ = env
    codebook = await _project_file(client, session, project)
    free = await _project_file(client, session, project, filename="notes.pdf")
    started = await _start(
        client,
        session,
        project,
        dataset_version_id=version["id"],
        documentation_file_ids=[codebook["id"]],
        intent=EXPLORE,
    )
    assert started.status_code == 201, started.text
    files = f"{PROJECTS}/{project['id']}/files"
    deleted = await client.delete(f"{files}/{codebook['id']}", headers=_headers(session))
    assert deleted.status_code == 409
    assert deleted.json()["error"]["code"] == "FILE_IN_USE"
    unused = await client.delete(f"{files}/{free['id']}", headers=_headers(session))
    assert unused.status_code == 200, unused.text


async def test_a_dataset_used_as_a_validation_source_cannot_be_deleted(env):
    _, client, session, project, version, _ = env
    uploaded = await upload_dataset(
        client, session, project["id"], name="Later year", content=SECOND_CSV, filename="later.csv"
    )
    second = uploaded.json()["data"]
    started = await _start(
        client,
        session,
        project,
        dataset_version_id=version["id"],
        validation_dataset_version_id=second["latest_version"]["id"],
        intent=EXPLORE,
    )
    assert started.status_code == 201, started.text
    deleted = await client.delete(
        f"{PROJECTS}/{project['id']}/datasets/{second['id']}", headers=_headers(session)
    )
    assert deleted.status_code == 409
    assert deleted.json()["error"]["code"] == "DATASET_IN_USE"
