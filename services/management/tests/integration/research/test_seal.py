"""The seal: written when the experiment design stage is accepted, tied to the dataset snapshot
and the data card, confirmatory only until a finished job used the confirmation rows, and handed
to later stages and to the job queue."""

import hashlib
import json
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from logos_contract import Inputs, Seal
from logos_contract.artifacts import DATASET_DATA_CARD
from logos_contract.base import (
    EXECUTION_RUN,
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    REVIEW_FINDINGS,
)
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.datasets.models import DatasetVersion
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.orchestrator import _with_run_seal
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

KEYS = ("dataset", "experiment_design", "execution")
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"} for key in KEYS
}
PIPELINES = {
    "default": [{"stage_key": "experiment_design", "engine": "experiment_design"}],
    "dataset_first": [{"stage_key": key, "engine": key} for key in KEYS],
}
ENGINE_KEY = {"X-Service-Key": "test-service-key"}
MASK = "c" * 64
CARD_JSON = {
    "title": "Survey",
    "n_rows": 12,
    "n_columns": 1,
    "source": {"filename": "d.csv", "format": "csv", "sha256": "a" * 64},
    "variables": [
        {
            "name": "x",
            "position": 0,
            "type": "numeric",
            "measure": "scale",
            "measure_source": "code",
            "summary": {"n_valid": 12, "n_missing": 0},
        }
    ],
    "split": {
        "seed": 1,
        "exploration_fraction": 0.5,
        "n_exploration": 6,
        "n_confirmation": 6,
        "mask_sha256": MASK,
    },
}
CARD = json.dumps(CARD_JSON).encode()
SPEC = {
    "plan_sha256": "b" * 64,
    "experiments": [
        {
            "experiment_id": "E1",
            "type": "analysis",
            "hypothesis_ids": ["H1"],
            "datasets": ["D1"],
            "baselines": [],
            "metrics": [],
            "controls": [],
            "plan_section": "## Experiment E1",
            "family": "mean_difference",
            "reference_level": "control",
        }
    ],
}
INDEX = json.dumps({"schema": EXPERIMENT_DESIGN_EXPERIMENT_INDEX} | SPEC).encode()


def _fakes(harness):
    fakes = {
        "dataset": FakeEngine(
            engine_key="dataset",
            stage_keys=["dataset"],
            output_schema=DATASET_DATA_CARD,
            callback_transport=harness.transport,
        ),
        "experiment_design": FakeEngine(
            engine_key="experiment_design",
            stage_keys=["experiment_design"],
            output_schema=EXPERIMENT_DESIGN_EXP_PLAN,
            input_schemas=[DATASET_DATA_CARD, REVIEW_FINDINGS],
            callback_transport=harness.transport,
        ),
        "execution": FakeEngine(
            engine_key="execution",
            stage_keys=["execution"],
            output_schema=EXECUTION_RUN,
            input_schemas=[EXPERIMENT_DESIGN_EXP_PLAN, REVIEW_FINDINGS],
            callback_transport=harness.transport,
        ),
    }
    fakes["dataset"].primary_content = CARD
    fakes["experiment_design"].extra_artifacts = [(EXPERIMENT_DESIGN_EXPERIMENT_INDEX, INDEX)]
    return fakes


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


async def _stage(harness, run_id, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
        )


async def _accept(harness, client, session, project, run, fakes, key):
    """Open the review gate of stage `key`, approve it and accept the stage."""
    stage = await _stage(harness, run["id"], key)
    await fakes[key].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    headers = mutation_headers(session["csrf_token"])
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    accepted = await client.post(f"{stage_url}/accept", json={}, headers=headers)
    assert accepted.status_code == 200, accepted.text


async def _sealed_run(env, *, finish=False):
    """A run whose dataset and experiment design stages are accepted; the execution stage is
    running, or accepted with `finish`."""
    harness, client, session, project, version, fakes = env
    body = {
        "domains": ["education"],
        "intent": {"kind": "test", "text": "Check whether the school explains exam scores"},
        "problem": "Does the school explain exam scores?",
        "dataset_version_id": version["id"],
    }
    started = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json=body,
        headers=mutation_headers(session["csrf_token"]),
    )
    assert started.status_code == 201, started.text
    run = started.json()["data"]
    for key in ("dataset", "experiment_design"):
        await _accept(harness, client, session, project, run, fakes, key)
    if finish:
        await _accept(harness, client, session, project, run, fakes, "execution")
    return run


async def _seals(harness):
    async with harness.factory() as db:
        return list(await db.scalars(select(ResearchSeal).order_by(ResearchSeal.created_at)))


async def _add_job(harness, seal, *, status="done", state="finished"):
    async with harness.factory() as db:
        stage = await db.scalar(
            select(StageRun).where(StageRun.research_run_id == seal.research_run_id)
        )
        db.add(
            RunnerJob(
                stage_run_id=stage.id,
                engine_key="execution",
                dataset_version_id=seal.dataset_version_id,
                kind="execute",
                request={"seal_id": str(seal.id)},
                state=state,
                result={"status": status} if state == "finished" else None,
            )
        )
        await db.commit()


async def test_the_seal_holds_the_hashes_of_the_plan_the_index_the_card_and_the_snapshot(env):
    harness, client, _, project, version, _ = env
    run = await _sealed_run(env)

    (seal,) = await _seals(harness)
    async with harness.factory() as db:
        stored = await db.get(DatasetVersion, UUID(version["id"]))
        artifacts = await db.scalars(
            select(RunArtifact).where(RunArtifact.run_id == UUID(run["id"]))
        )
        by_schema = {a.schema_id: a for a in artifacts}
    case = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]["case"]

    assert seal.plan_sha256 == by_schema[EXPERIMENT_DESIGN_EXP_PLAN].sha256
    assert seal.spec_sha256 == hashlib.sha256(INDEX).hexdigest()
    assert seal.spec_sha256 == by_schema[EXPERIMENT_DESIGN_EXPERIMENT_INDEX].sha256
    assert seal.card_sha256 == hashlib.sha256(CARD).hexdigest()
    assert seal.snapshot_sha256 == stored.sha256
    assert seal.split_mask_sha256 == MASK
    assert seal.dataset_version_id == stored.id
    assert seal.case_version == case["version"]
    assert seal.confirmatory is True
    assert case["dataset"] == {
        "dataset_version_id": version["id"],
        "snapshot_sha256": stored.sha256,
        "card_sha256": hashlib.sha256(CARD).hexdigest(),
        "storage": "platform",
    }


async def test_a_stage_after_experiment_design_gets_the_seal_and_earlier_ones_do_not(env):
    harness, _, _, _, _, fakes = env
    await _sealed_run(env)

    (seal,) = await _seals(harness)
    (request,) = fakes["execution"].requests
    sent = Seal.model_validate(request.inputs.params["seal"])
    assert (sent.seal_id, sent.spec_sha256, sent.confirmatory) == (
        str(seal.id),
        seal.spec_sha256,
        True,
    )
    assert "seal" not in fakes["experiment_design"].requests[0].inputs.params
    assert "seal" not in fakes["dataset"].requests[0].inputs.params


async def test_a_second_seal_after_a_finished_confirmatory_job_is_not_confirmatory(env):
    harness = env[0]
    await _sealed_run(env, finish=True)
    (first,) = await _seals(harness)
    await _add_job(harness, first)

    await _sealed_run(env)

    first, second = await _seals(harness)
    assert (first.confirmatory, second.confirmatory) == (True, False)


@pytest.mark.parametrize(
    ("status", "state"),
    [("failed_technical", "finished"), ("done", "running")],
)
async def test_a_job_without_a_done_result_keeps_the_next_seal_confirmatory(env, status, state):
    harness = env[0]
    await _sealed_run(env, finish=True)
    (first,) = await _seals(harness)
    await _add_job(harness, first, status=status, state=state)

    await _sealed_run(env)

    assert [seal.confirmatory for seal in await _seals(harness)] == [True, True]


async def test_a_job_of_a_seal_that_was_not_confirmatory_does_not_count(env):
    harness = env[0]
    await _sealed_run(env, finish=True)
    (first,) = await _seals(harness)
    async with harness.factory() as db:
        row = await db.get(ResearchSeal, first.id)
        row.confirmatory = False
        await db.commit()
    await _add_job(harness, first)

    await _sealed_run(env)

    assert [seal.confirmatory for seal in await _seals(harness)] == [False, True]


def _job(version, seal, **more):
    return {
        "kind": "execute",
        "dataset_version_id": version["id"],
        "snapshot_sha256": seal.snapshot_sha256,
        "seal_id": str(seal.id),
        "spec_sha256": seal.spec_sha256,
        "spec": SPEC,
        "card": CARD_JSON,
        "seed": 7,
    } | more


async def test_the_job_queue_refuses_a_seal_that_is_not_the_runs_or_a_changed_spec(env):
    harness, client, _, _, version, _ = env
    run = await _sealed_run(env)
    (seal,) = await _seals(harness)
    stage = await _stage(harness, run["id"], "execution")
    path = f"/api/v1/internal/engines/execution/runs/{stage.id}/jobs"

    for more in (
        {"seal_id": str(UUID(int=1))},
        {"seal_id": "not-a-seal"},
        {"spec_sha256": "0" * 64},
    ):
        refused = await client.post(path, json=_job(version, seal, **more), headers=ENGINE_KEY)
        assert refused.status_code == 409, refused.text
        assert refused.json()["code"] == "SEAL_MISMATCH"

    accepted = await client.post(path, json=_job(version, seal), headers=ENGINE_KEY)
    assert accepted.status_code == 201, accepted.text


async def test_the_seal_of_another_run_is_refused(env):
    harness, client, _, _, version, _ = env
    await _sealed_run(env, finish=True)
    run = await _sealed_run(env)
    first, _ = await _seals(harness)
    stage = await _stage(harness, run["id"], "execution")

    refused = await client.post(
        f"/api/v1/internal/engines/execution/runs/{stage.id}/jobs",
        json=_job(version, first),
        headers=ENGINE_KEY,
    )

    assert refused.status_code == 409
    assert refused.json()["code"] == "SEAL_MISMATCH"


async def test_a_stage_or_pipeline_the_settings_do_not_know_gets_no_seal_and_no_crash(env):
    harness = env[0]
    run = await _sealed_run(env)
    execution = await _stage(harness, run["id"], "execution")
    inputs = Inputs(artifacts=[], params={})
    async with harness.factory() as db:
        stored = await db.get(ResearchRun, UUID(run["id"]))
        unknown_stage = SimpleNamespace(stage_key="not_in_pipeline")
        assert await _with_run_seal(db, harness.app.state, stored, unknown_stage, inputs) is inputs
        stored.pipeline_key = "not_a_pipeline"
        assert await _with_run_seal(db, harness.app.state, stored, execution, inputs) is inputs
