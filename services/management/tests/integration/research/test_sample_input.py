"""A run of a pipeline that starts from an experiment's results, asked for without them, takes
the sample results, their case, its settled charter and their literature cards where the server
allows it; the pipeline's own engine settings reach its stage."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
from logos_contract import PLATFORM_EXPERIMENT_RESULT, ResearchCase
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE, EvidenceArtifact, ExperimentResultPackage
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import PiConsultation, RunArtifact
from management.research.sample_input import SAMPLE
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.fakes.pi import FakePI, pi_overrides
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.pi_env import critic_reply
from tests.helpers.projects import PROJECTS, create_project

ENGINES = {"writing": {"base_url": "http://writing.test", "service_key": "test-service-key"}}
PIPELINES = {
    "default": [{"stage_key": "writing", "engine": "writing"}],
    "writing_outline": [
        {"stage_key": "writing", "engine": "writing", "settings": {"stop_after": "contracts"}}
    ],
}


@asynccontextmanager
async def _env(tmp_path, **settings):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES, **settings) as h:
        fake = FakeEngine(
            engine_key="writing",
            stage_keys=["writing"],
            input_schemas=[PLATFORM_EXPERIMENT_RESULT, HYPOTHESIS_EVIDENCE],
            output_schema="writing.manuscript_tree/v1",
            callback_transport=h.transport,
        )
        registry = EngineRegistry(
            {
                "writing": EngineClient(
                    "writing",
                    EngineSettings(**ENGINES["writing"]),
                    transport=httpx.ASGITransport(app=fake.app),
                )
            }
        )
        h.app.state.engines = registry
        h.engines = registry
        async with h.client() as client:
            session = await login(h, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(h, session["user"]["id"])
            yield h, client, session, project, fake


async def _start(client, session, project, **body):
    return await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={"review_mode": "auto", **body},
        headers=mutation_headers(session["csrf_token"]),
    )


async def test_a_run_from_sample_results_hands_the_stage_the_results_cards_and_settings(
    tmp_path,
):
    async with _env(tmp_path, writing_sample_input=True) as (h, client, session, project, fake):
        response = await _start(client, session, project, pipeline="writing_outline")
        assert response.status_code == 201, response.text
        run = response.json()["data"]
        assert run["sample_input"] is True and run["pipeline_key"] == "writing_outline"
        # The case comes with the sample: the researcher typed none.
        assert "first semester" in run["case"]["problem"]["text"]
        req = fake.requests[-1]
        assert req.settings["stop_after"] == "contracts"
        refs = req.inputs.artifacts
        assert [(r.schema_id, r.primary) for r in refs] == [
            (PLATFORM_EXPERIMENT_RESULT, True),
            (HYPOTHESIS_EVIDENCE, False),
        ]
        ResearchCase.model_validate(req.inputs.params["case"])
        async with h.factory() as db:
            stored = (
                await db.scalars(select(RunArtifact).where(RunArtifact.stage_run_id.is_(None)))
            ).all()
            assert {a.artifact_metadata["origin"] for a in stored} == {"sample"}
            for a in stored:
                assert await h.app.state.file_store.exists(a.storage_key)
        again = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")
        assert again.json()["data"]["sample_input"] is True


async def test_a_run_from_sample_results_starts_chartered_and_the_pi_still_follows_it(tmp_path):
    settings = {"writing_sample_input": True, **pi_overrides()}
    async with _env(tmp_path, **settings) as (h, client, session, project, fake):
        pi = FakePI(h).install()
        fake.scripted()
        response = await _start(client, session, project, pipeline="writing_outline")
        assert response.status_code == 201, response.text
        run = response.json()["data"]
        # The charter was approved on the run that produced the results: it is not asked for
        # again, and the first stage starts at once with the case settled on it.
        assert not pi.of_kind("charter")
        assert len(fake.requests) == 1
        charter = json.loads((SAMPLE / "charter.json").read_text())
        case = fake.requests[0].inputs.params["case"]
        assert case["status"] == "settled" and case["charter"] == charter
        state = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/pi")).json()
        assert state["data"]["charter_status"] == "settled"
        assert state["data"]["charter"] == charter
        # The PI reads the finished stage as on any run, against that charter.
        env = SimpleNamespace(pi=pi)
        await critic_reply(env)
        (outcome,) = pi.of_kind("stage_outcome")
        assert outcome.case.charter.objectives == charter["objectives"]
        async with h.factory() as db:
            kinds = {c.kind for c in await db.scalars(select(PiConsultation))}
        assert kinds == {"stage_review", "stage_outcome"}


async def test_without_the_server_s_leave_a_run_needs_results_of_its_own(tmp_path):
    async with _env(tmp_path) as (_, client, session, project, fake):
        response = await _start(client, session, project, pipeline="writing_outline")
        assert response.status_code == 422 and response.json()["error"]["code"] == "ERP_REQUIRED"
        assert not fake.requests


async def test_an_unknown_pipeline_and_a_run_without_its_intent_are_refused(tmp_path):
    async with _env(tmp_path, writing_sample_input=True) as (_, client, session, project, _f):
        unknown = await _start(client, session, project, pipeline="nowhere")
        assert (
            unknown.status_code == 422 and unknown.json()["error"]["code"] == "PIPELINE_NOT_FOUND"
        )
        bare = await _start(client, session, project, problem="Does study time matter at all?")
        assert bare.status_code == 422


def test_the_sample_is_a_valid_package_with_real_cards_and_gaps():
    ExperimentResultPackage.model_validate_json((SAMPLE / "experiment_result.json").read_text())
    evidence = EvidenceArtifact.model_validate_json((SAMPLE / "evidence.json").read_text())
    cited = [c for c in evidence.cards if c.hypothesis_ids]
    assert len(cited) == 8 and all(c.doi for c in cited)
    # The gaps the run's hypotheses narrow, each with the cards that show it (one has no DOI:
    # the writing stage leaves a source it cannot verify uncited).
    assert [(g.gap_id, g.hypothesis_ids) for g in evidence.gaps] == [
        ("G2", ["H1", "H2"]),
        ("G3", ["H3"]),
        ("G4", ["H4"]),
    ]
    assert len(evidence.cards) == 12


async def test_the_server_s_sample_names_which_study_a_run_from_sample_results_takes(tmp_path):
    settings = {"writing_sample_input": True, "writing_sample": "bike"}
    async with _env(tmp_path, **settings) as (h, client, session, project, fake):
        response = await _start(client, session, project, pipeline="writing_outline")
        assert response.status_code == 201, response.text
        run = response.json()["data"]
        assert "bikes rented" in run["case"]["problem"]["text"]
        assert run["case"]["domains"] == ["transportation", "machine learning"]
        async with h.factory() as db:
            stored = (
                await db.scalars(select(RunArtifact).where(RunArtifact.stage_run_id.is_(None)))
            ).all()
        assert {a.artifact_metadata["sample"] for a in stored} == {"bike"}
        assert {a.filename for a in stored} == {"experiment_result.json", "evidence.json"}


def test_every_sample_of_the_build_is_a_whole_package_with_its_case_and_charter():
    from logos_contract import Charter
    from logos_contract.artifacts.experiment_result import check_result_package

    from management.research.sample_input import SAMPLES, sample_case, sample_names

    assert sample_names() == ["bike", "dropout"]
    for name in sample_names():
        folder = SAMPLES / name
        pkg = ExperimentResultPackage.model_validate_json(
            (folder / "experiment_result.json").read_text()
        )
        assert check_result_package(pkg) == [], name
        evidence = EvidenceArtifact.model_validate_json((folder / "evidence.json").read_text())
        assert evidence.cards and evidence.gaps, name
        Charter.model_validate_json((folder / "charter.json").read_text())
        assert sample_case(name).problem, name
