import hashlib
import io
import json
import subprocess
import sys
import zipfile
from uuid import UUID

import httpx
import pytest
from logos_contract import (
    HYPOTHESIS_HYPOTHESES,
    PLATFORM_DATASET,
    PLATFORM_EXPERIMENT_RESULT,
    OutputDecl,
)
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    PROJECT_VIEWS,
)
from logos_contract.base import REVIEW_FINDINGS
from logos_contract.erp import ErpSection, section_key
from logos_contract.handoff_finding import FindingAnswer, ResearchFinding
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.datasets.models import DatasetVersion
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import ResearchRun, RunArtifact, StageDecision, StageRun
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness, open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import ready_project, start_run
from tests.integration.research.test_run_export import add_artifact, add_stage
from tests.integration.research.test_seal import CARD, INDEX

PLAN = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "More hours go with higher scores.",
            "program": {"experiment_id": "H1-main", "exposure": ["hours"], "outcome": ["score"]},
            "decision_rule": {"sesoi": 1.0, "direction": "> 0"},
        }
    ]
}
BUNDLE = {
    "verdicts": [
        {
            "experiment_id": "H1-main",
            "hypothesis_id": "H1",
            "verdict": "supported",
            "execution_status": {"state": "computed"},
            "assessment": {"value": "supported", "codes": [], "reason": "supported"},
        }
    ],
    "confirmatory_results": [
        {"experiment_id": "H1-main", "n_used": 10, "estimate": {"value": 2.0}}
    ],
}


RESULT_PACKAGE = {
    "quality": {
        "trust": {
            "H1": {
                "specifications": 7,
                "same_sign": 6,
                "exclude_zero": 5,
                "power_at_sesoi": 0.36,
                "failed_checks": ["H1-fork-1-heteroscedasticity"],
            }
        },
        "assurance": {"conditions": ["condition-marker 3 blind checks covered H1"]},
    },
    "results": {
        "checks": [
            {
                "check_id": "H1-fork-1-heteroscedasticity",
                "analysis_id": "H1-analysis",
                "assumption": "heteroscedasticity",
                "status": "violated",
                "evidence": "value 0.0011 evidence-marker",
            }
        ],
        "confounding_sensitivity": [
            {
                "comparison_id": "H1-main",
                "hypothesis_id": "H1",
                "status": "computed",
                "measure": "smd",
                "evalue_point": 2.17,
                "evalue_limit": 1.4,
            }
        ],
        "next_steps": [
            {
                "what": "alternative",
                "why": "why-marker",
                "test": "test-marker",
                "runnable": True,
                "check": {"op": "spread", "result": {"bp_p": 0.013}},
            }
        ],
    },
    "provenance": {
        "code": [
            {
                "code_id": "pipeline-source",
                "kind": "pipeline",
                "entrypoint": "the pipeline",
                "command": "none",
                "sha256": "ab" * 32,
            }
        ]
    },
}


def blob(value: dict) -> bytes:
    return json.dumps(value).encode()


@pytest.mark.asyncio
async def test_the_research_package_is_stable_pinned_to_its_artifacts_and_holds_no_dataset(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        assert (await client.get(base)).status_code == 404

        design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        execution = await add_stage(harness, run["id"], "execution", "execution")
        await add_artifact(
            harness,
            run["id"],
            design,
            "plan.json",
            blob(PLAN),
            version=1,
            schema_id="experiment_design.plan/v1",
        )
        await add_artifact(
            harness,
            run["id"],
            execution,
            "bundle.json",
            blob(BUNDLE),
            version=1,
            schema_id="execution.bundle/v1",
        )
        await add_artifact(harness, run["id"], execution, "results.md", b"# Results\n")
        await add_artifact(harness, run["id"], execution, "planted.csv", b"hours,score\n1,2\n")

        first = (await client.get(base)).json()["data"]
        second = (await client.get(base)).json()["data"]
        archive = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/export")).content))

        assert first["package_hash"] == second["package_hash"]
        async with harness.factory() as db:
            stored = {
                a.sha256
                for a in await db.scalars(
                    select(RunArtifact).where(RunArtifact.run_id == UUID(run["id"]))
                )
            }
            dataset = await db.get(DatasetVersion, UUID(version["id"]))
            assert await harness.app.state.file_store.exists(dataset.storage_key)
            assert hashlib.sha256(b"hours,score\n1,2\n").hexdigest() in stored
        assert {f["path"] for f in first["files"]} == {
            "objects/experiment_design.plan.v1.json",
            "objects/execution.bundle.v1.json",
            "files/results.md",
        }
        assert all(f["sha256"] in stored for f in first["files"])
        assert sorted(archive.namelist()) == [
            "README.md",
            "files/results.md",
            "objects/execution.bundle.v1.json",
            "objects/experiment_design.plan.v1.json",
            "references.bib",
            "report.html",
            "research_package.json",
            "research_report.md",
        ]


@pytest.mark.asyncio
async def test_the_plan_as_written_and_the_data_card_are_members_and_no_other_stage_file_is(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        dataset = await add_stage(harness, run["id"], "dataset", "dataset")
        design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        execution = await add_stage(harness, run["id"], "execution", "execution")
        await add_artifact(
            harness,
            run["id"],
            dataset,
            "data_card.md",
            b"# Data card\n",
            version=1,
            schema_id="dataset.data_card_markdown/v1",
        )
        await add_artifact(
            harness,
            run["id"],
            design,
            "exp_plan.md",
            b"# Plan\n",
            version=1,
            schema_id="experiment_design.exp_plan/v1",
        )
        await add_artifact(harness, run["id"], design, "notes.md", b"# A note\n")
        await add_artifact(
            harness,
            run["id"],
            execution,
            "bundle.json",
            blob(BUNDLE),
            version=1,
            schema_id="execution.bundle/v1",
        )

        paths = {f["path"] for f in (await client.get(base)).json()["data"]["files"]}
        archive = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/export")).content))

        assert {"files/exp_plan.md", "files/data_card.md"} <= paths
        assert "files/notes.md" not in paths
        assert archive.read("files/exp_plan.md") == b"# Plan\n"


@pytest.mark.asyncio
async def test_a_limit_a_stage_stated_reaches_the_manifest_and_the_report(
    harness: Harness,
) -> None:
    limit = {
        "stage": "experiment_design",
        "item": "power_note",
        "label": "a power calculation for the main test",
        "reason": "the repair ended before a calculation was made",
    }
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        execution = await add_stage(harness, run["id"], "execution", "execution")
        plan = await add_artifact(
            harness,
            run["id"],
            design,
            "plan.json",
            blob(PLAN),
            version=1,
            schema_id="experiment_design.plan/v1",
            metadata={"stated_limits": []},
        )
        await add_artifact(
            harness,
            run["id"],
            execution,
            "bundle.json",
            blob(BUNDLE),
            version=1,
            schema_id="execution.bundle/v1",
        )

        async def read() -> tuple[dict, str]:
            manifest = (await client.get(base)).json()["data"]
            report = (await client.get(f"{base}/report?original=true")).text
            return manifest, report

        manifest, report = await read()
        assert manifest["stated_limits"] == []
        assert limit["label"] not in report

        async with harness.factory() as db:
            row = await db.get(RunArtifact, plan)
            row.artifact_metadata = {"stated_limits": [limit, {"junk": 1}]}
            await db.commit()

        manifest, report = await read()
        assert manifest["stated_limits"] == [limit]
        assert limit["label"] in report and limit["reason"] in report

        held = RESULT_PACKAGE
        step = held["results"]["next_steps"][0]
        for held_value in (
            held["quality"]["assurance"]["conditions"][0],
            held["results"]["checks"][0]["evidence"],
            held["provenance"]["code"][0]["sha256"],
            step["test"],
            json.dumps(step["check"]["result"]),
        ):
            assert held_value not in report
        await add_artifact(
            harness,
            run["id"],
            execution,
            "result.json",
            blob(held),
            version=1,
            schema_id=PLATFORM_EXPERIMENT_RESULT,
        )
        _, report = await read()
        trust = held["quality"]["trust"]["H1"]
        sensitivity = held["results"]["confounding_sensitivity"][0]
        for held_value in (
            *(str(trust[k]) for k in ("specifications", "same_sign", "exclude_zero")),
            trust["failed_checks"][0],
            held["results"]["checks"][0]["check_id"],
            held["results"]["checks"][0]["evidence"],
            str(sensitivity["evalue_point"]),
            held["quality"]["assurance"]["conditions"][0],
            step["why"],
            step["test"],
            json.dumps(step["check"]["result"]),
            held["provenance"]["code"][0]["sha256"],
        ):
            assert held_value in report


@pytest.mark.asyncio
async def test_a_later_round_with_no_result_package_leaves_the_last_delivered_package_and_says_so(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        first_design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        first = await add_stage(harness, run["id"], "execution", "execution")
        delivered = [
            await add_artifact(
                harness,
                run["id"],
                stage,
                name,
                blob(body),
                version=1,
                schema_id=schema,
            )
            for stage, name, body, schema in (
                (first_design, "plan.json", PLAN, PLAN_SCHEMA),
                (first, "bundle.json", BUNDLE, BUNDLE_SCHEMA),
                (first, "result.json", RESULT_PACKAGE, PLATFORM_EXPERIMENT_RESULT),
            )
        ]
        # a send-back supersedes both stages, and the round it starts ends with no result package
        later_design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        later = await add_stage(harness, run["id"], "execution", "execution")
        for stage, name, body, schema in (
            (later_design, "plan.json", {**PLAN, "round": 3}, PLAN_SCHEMA),
            (later, "bundle.json", {**BUNDLE, "round": 3}, BUNDLE_SCHEMA),
        ):
            await add_artifact(
                harness, run["id"], stage, name, blob(body), version=1, schema_id=schema
            )
        async with harness.factory() as db:
            for stage_id, status, iteration in (
                (first_design, "SUPERSEDED", 2),
                (first, "SUPERSEDED", 2),
                (later_design, "ACCEPTED", 3),
                (later, "ACCEPTED", 3),
            ):
                row = await db.get(StageRun, stage_id)
                row.status, row.iteration = status, iteration
            await db.commit()

        package = (await client.get(base)).json()["data"]

        async with harness.factory() as db:
            held = {
                a.sha256
                for a in await db.scalars(select(RunArtifact).where(RunArtifact.id.in_(delivered)))
            }
        assert {f["sha256"] for f in package["files"]} == held
        assert [x["item"] for x in package["stated_limits"]] == ["later_rounds_without_package"]


# --- a run that ends at Execution, and a manuscript asked for afterwards ----------------------

PLAN_SCHEMA = "experiment_design.plan/v1"
BUNDLE_SCHEMA = "execution.bundle/v1"
RESEARCH = ("dataset", "hypothesis", "experiment_design", "execution")
FLOW_ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"}
    for key in (*RESEARCH, "writing")
}
FLOW_PIPELINES = {
    "research": [
        {"stage_key": key, "engine": key}
        | ({"loop_back_to": ["hypothesis", "experiment_design"]} if key == "execution" else {})
        for key in RESEARCH
    ],
    "dataset_first": [
        {"stage_key": key, "engine": key}
        | ({"loop_back_to": ["hypothesis", "experiment_design"]} if key == "execution" else {})
        for key in (*RESEARCH, "writing")
    ],
    "manuscript": [{"stage_key": "writing", "engine": "writing"}],
}


def _flow_fakes(harness):
    def fake(key, output, inputs):
        return FakeEngine(
            engine_key=key,
            stage_keys=[key],
            output_schema=output,
            input_schemas=inputs,
            auto_revision=False,
            callback_transport=harness.transport,
        )

    fakes = {
        "dataset": fake("dataset", DATASET_DATA_CARD, []),
        "hypothesis": fake(
            "hypothesis", HYPOTHESIS_HYPOTHESES, [DATASET_DATA_CARD, PLATFORM_DATASET]
        ),
        "experiment_design": fake(
            "experiment_design", PLAN_SCHEMA, [HYPOTHESIS_HYPOTHESES, REVIEW_FINDINGS]
        ),
        "execution": fake("execution", BUNDLE_SCHEMA, [PLAN_SCHEMA, REVIEW_FINDINGS]),
        "writing": fake(
            "writing", "writing.manuscript/v1", [PLATFORM_EXPERIMENT_RESULT, HYPOTHESIS_HYPOTHESES]
        ),
    }
    fakes["dataset"].primary_content = CARD  # with the index below, the design accept seals
    fakes["experiment_design"].extra_artifacts = [(EXPERIMENT_DESIGN_EXPERIMENT_INDEX, INDEX)]
    fakes["experiment_design"].primary_content = blob(PLAN)
    fakes["execution"].primary_content = blob(BUNDLE)
    fakes["execution"].extra_artifacts = [(PLATFORM_EXPERIMENT_RESULT, blob({"results": []}))]
    execution = fakes["execution"].capabilities
    fakes["execution"].capabilities = execution.model_copy(
        update={
            "output_schemas": [
                *execution.output_schemas,
                OutputDecl(schema=PLATFORM_EXPERIMENT_RESULT),
            ]
        }
    )
    return fakes


class Flow:
    def __init__(self, harness, client, session, fakes):
        self.harness, self.client, self.session, self.fakes = harness, client, session, fakes
        self.headers = mutation_headers(session["csrf_token"])
        self.projects: dict[str, str] = {}  # run id: project id

    def url(self, run_id, tail=""):
        return f"{PROJECTS}/{self.projects[run_id]}/runs/{run_id}{tail}"

    async def start(self, pipeline, mode=None):
        """A run of `pipeline` in a project of its own, so no other run shapes its inputs."""
        project = await create_project(self.client, self.session)
        version = (await upload_dataset(self.client, self.session, project["id"])).json()["data"][
            "latest_version"
        ]
        self.project = project
        response = await self.client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={
                "pipeline": pipeline,
                "domains": ["education"],
                "dataset_version_id": version["id"],
                "problem": "Does study time affect exam performance?",
                "intent": {"kind": "test", "text": "Check whether study time explains scores"},
                **({"interaction_mode": mode} if mode else {}),
            },
            headers=self.headers,
        )
        assert response.status_code == 201, response.text
        run_id = response.json()["data"]["id"]
        self.projects[run_id] = project["id"]
        self.version = version
        return run_id

    async def visit_again(self, earlier: str) -> str:
        """A new run in the project of ``earlier``, on the same dataset file."""
        project = self.projects[earlier]
        response = await self.client.post(
            f"{PROJECTS}/{project}/runs",
            json={
                "pipeline": "research",
                "domains": ["education"],
                "dataset_version_id": self.version["id"],
                "problem": "Does study time affect exam performance?",
                "intent": {"kind": "test", "text": "Check whether study time explains scores"},
            },
            headers=self.headers,
        )
        assert response.status_code == 201, response.text
        run_id = response.json()["data"]["id"]
        self.projects[run_id] = project
        return run_id

    async def newest(self, run_id, key):
        async with self.harness.factory() as db:
            return await db.scalar(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key)
                .order_by(StageRun.created_at.desc())
                .limit(1)
            )

    async def finish(self, run_id, key, *, accept=True):
        row = await self.newest(run_id, key)
        stage_url = self.url(run_id, f"/stages/{row.id}")
        await self.fakes[key].open_review_gate(row.engine_run_id)
        run = (await self.client.get(self.url(run_id))).json()["data"]
        gate = run["current_stage"]["open_gate"]["gate_id"]
        approved = await self.client.post(
            f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=self.headers
        )
        assert approved.status_code == 200, approved.text
        if not accept:
            return
        body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
        accepted = await self.client.post(f"{stage_url}/accept", json=body, headers=self.headers)
        assert accepted.status_code == 200, accepted.text

    async def through_execution(self, run_id):
        for key in RESEARCH:
            await self.finish(run_id, key)

    async def package(self, run_id):
        response = await self.client.get(self.url(run_id, "/research-package"))
        assert response.status_code == 200, response.text
        return response.json()["data"]["package_hash"]

    async def manuscript(self, run_id, package_hash):
        return await self.client.post(
            self.url(run_id, "/research-package/manuscript"),
            json={"package_hash": package_hash},
            headers=self.headers,
        )

    async def run_status(self, run_id):
        return (await self.client.get(self.url(run_id))).json()["data"]["status"]


@pytest.fixture
async def flow(tmp_path):
    async with open_harness(tmp_path, engines=FLOW_ENGINES, pipelines=FLOW_PIPELINES) as harness:
        fakes = _flow_fakes(harness)
        registry = EngineRegistry(
            {
                key: EngineClient(
                    key,
                    EngineSettings(**FLOW_ENGINES[key]),
                    transport=httpx.ASGITransport(app=fake.app),
                )
                for key, fake in fakes.items()
            }
        )
        harness.app.state.engines = registry
        harness.engines = registry
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            await seed_models(harness, session["user"]["id"])
            yield Flow(harness, client, session, fakes)


def received(request):
    """What a writing stage was given: each input's schema and role, and the params it holds."""
    return (
        sorted((ref.schema_id, ref.primary) for ref in request.inputs.artifacts),
        sorted(request.inputs.params),
        request.inputs.decisions.actor if request.inputs.decisions else None,
    )


async def test_a_research_run_completes_at_execution_and_a_manuscript_reads_its_package(flow):
    writing = flow.fakes["writing"]
    today = await flow.start("dataset_first")
    await flow.through_execution(today)
    assert len(writing.requests) == 1  # the writing stage of a dataset_first run, as today

    source = await flow.start("research")
    await flow.through_execution(source)
    assert await flow.run_status(source) == "completed"
    assert len(writing.requests) == 1  # the research run never started a writing stage
    package_hash = await flow.package(source)

    started = await flow.manuscript(source, package_hash)
    assert started.status_code == 201, started.text
    manuscript = started.json()["data"]["run_id"]
    flow.projects[manuscript] = flow.projects[source]
    assert len(writing.requests) == 2
    assert received(writing.requests[1]) == received(writing.requests[0])
    assert "seal" in writing.requests[0].inputs.params
    primary = next(ref for ref in writing.requests[1].inputs.artifacts if ref.primary)
    download = await flow.client.get(
        primary.download_url, headers={"X-Service-Key": "test-service-key"}
    )
    assert download.status_code == 200 and json.loads(download.content) == BUNDLE
    assert (await flow.newest(manuscript, "writing")).status == "RUNNING"
    async with flow.harness.factory() as db:
        # the package's files are copied onto the run itself; a stage's own inputs (the project
        # view the Platform builds for it) belong to that stage
        copies = list(
            await db.scalars(
                select(RunArtifact).where(
                    RunArtifact.run_id == UUID(manuscript), RunArtifact.stage_run_id.is_(None)
                )
            )
        )
        assert copies
        assert {c.artifact_metadata["package_hash"] for c in copies} == {package_hash}
        assert {c.artifact_metadata["source_run_id"] for c in copies} == {source}

    assert await flow.run_status(source) == "completed"
    assert await flow.package(source) == package_hash
    stop = await flow.client.post(flow.url(manuscript, "/stop"), json={}, headers=flow.headers)
    assert stop.status_code == 200, stop.text
    again = await flow.manuscript(source, package_hash)  # a new attempt, not an overwrite
    assert again.status_code == 201, again.text
    assert again.json()["data"]["run_id"] != manuscript
    assert await flow.run_status(source) == "completed"
    assert await flow.package(source) == package_hash


async def handoff_stops(flow, run_id):
    events = (await flow.client.get(flow.url(run_id, "/events"))).json()["data"]
    return [
        e["payload"]
        for e in events
        if e["type"] == "attention.required"
        and e["payload"].get("reason") == "next_stage_input_missing"
    ]


async def test_a_research_run_that_ends_without_a_result_package_says_so_and_can_still_be_accepted(
    flow,
):
    handed = await flow.start("research")
    await flow.through_execution(handed)
    assert await handoff_stops(flow, handed) == []  # positive control: a package was made

    flow.fakes["execution"].extra_artifacts = []
    bare = await flow.start("research")
    await flow.through_execution(bare)  # accepting still works
    stops = await handoff_stops(flow, bare)
    assert [s["missing"] for s in stops] == [[PLATFORM_EXPERIMENT_RESULT]]
    assert "target_stage_key" not in stops[0]
    assert await flow.run_status(bare) == "completed"
    # the run read says what was learned; a run with a package has no such card (positive control)
    assert (await flow.client.get(flow.url(handed))).json()["data"]["outcome"] is None
    shown = (await flow.client.get(flow.url(bare))).json()["data"]
    learned = shown["outcome"]["learned"]
    assert shown["case"]["problem"]["text"] in learned[0]
    assert any("hours" in line and "score" in line for line in learned[1:])
    assert shown["outcome"]["stopped"] and shown["outcome"]["next_step"]

    # an explore round whose researcher chose findings: they go back to the design stage
    chosen = {"node_id": "n02", "hypothesis_id": "H1", "line": "H1: the planned analysis"}
    flow.fakes["execution"].primary_content = blob({**BUNDLE, "chosen_findings": [chosen]})
    explored = await flow.start("research")
    await flow.through_execution(explored)
    (stop,) = await handoff_stops(flow, explored)
    assert stop["target_stage_key"] == "experiment_design"
    assert stop["repair"] is None


# a run that goes on to writing stops the same way: the writing stage takes no explore round
@pytest.mark.parametrize("pipeline", ["research", "dataset_first"])
async def test_an_auto_run_that_explored_stops_at_the_design_stage_for_the_researcher(
    flow, pipeline
):
    chosen = {"node_id": "n02", "hypothesis_id": "H1", "line": "H1: the planned analysis"}
    execution = flow.fakes["execution"]
    execution.extra_artifacts = []
    execution.primary_content = blob({**BUNDLE, "chosen_findings": [chosen]})
    run = await flow.start(pipeline, mode="auto")
    for key in RESEARCH:
        row = await flow.newest(run, key)
        await flow.fakes[key].open_review_gate(row.engine_run_id)  # auto: publishes at once
        if key != "execution":
            body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
            accepted = await flow.client.post(
                flow.url(run, f"/stages/{row.id}/accept"), json=body, headers=flow.headers
            )
            assert accepted.status_code == 200, accepted.text

    events = (await flow.client.get(flow.url(run, "/events"))).json()["data"]
    (stop,) = await handoff_stops(flow, run)
    assert stop["target_stage_key"] == "experiment_design"
    assert await flow.run_status(run) != "completed"
    ended = [
        e
        for e in events
        if e["type"] == "decision.recorded" and e["payload"].get("action") == "end"
    ]
    assert ended == []

    sender = await flow.newest(run, "execution")
    sent = await flow.client.post(
        flow.url(run, f"/stages/{sender.id}/send-back"),
        json={"target_stage_key": "experiment_design", "note": "lock it", "artifact_ids": []},
        headers=flow.headers,
    )
    assert sent.status_code == 200, sent.text
    design = await flow.newest(run, "experiment_design")
    assert design.config_snapshot["inputs"]["chosen_findings"] == [chosen]
    assert await flow.run_status(run) not in {"completed", "failed"}


@pytest.mark.parametrize("broken", ["dataset", "hypothesis", "experiment_design", "execution"])
async def test_a_failure_at_any_research_stage_still_tells_the_researcher_where_they_stand(
    flow, broken
):
    run = await flow.start("research")
    for key in RESEARCH[: RESEARCH.index(broken)]:
        await flow.finish(run, key)
    row = await flow.newest(run, broken)
    await flow.fakes[broken].fail(row.engine_run_id, "ENGINE_BROKE", "the engine broke")

    shown = (await flow.client.get(flow.url(run))).json()["data"]
    assert shown["status"] == "failed"
    outcome = shown["outcome"]
    assert shown["case"]["problem"]["text"] in outcome["learned"][0]
    assert outcome["stopped"] and outcome["next_step"]
    # what the finished design would compare is kept once it exists
    planned = any("hours" in line and "score" in line for line in outcome["learned"][1:])
    assert planned == (broken == "execution")


async def test_a_send_back_after_a_confirm_round_goes_on_with_the_findings_it_confirmed(flow):
    chosen = {"node_id": "n02", "hypothesis_id": "H1", "line": "H1: the planned analysis"}
    execution = flow.fakes["execution"]
    execution.extra_artifacts = []
    execution.primary_content = blob({**BUNDLE, "chosen_findings": [chosen]})
    await flow.harness.set_platform(max_iterations=5)
    run = await flow.start("research")
    await flow.through_execution(run)  # the explore round: the researcher chose a finding

    async def send_back_to_design():
        sender = await flow.newest(run, "execution")
        response = await flow.client.post(
            flow.url(run, f"/stages/{sender.id}/send-back"),
            json={"target_stage_key": "experiment_design", "note": "again", "artifact_ids": []},
            headers=flow.headers,
        )
        assert response.status_code == 200, response.text
        design = await flow.newest(run, "experiment_design")
        return design.config_snapshot["inputs"]["chosen_findings"]

    assert await send_back_to_design() == [chosen]
    await flow.finish(run, "experiment_design", accept=False)
    before = await flow.newest(run, "experiment_design")
    revision = await flow.client.post(
        flow.url(run, f"/stages/{before.id}/send-back"),
        json={
            "target_stage_key": "experiment_design",
            "mode": "revise",
            "note": "Clarify the reason for the adjustment already planned.",
        },
        headers=flow.headers,
    )
    assert revision.status_code == 200, revision.text
    after = await flow.newest(run, "experiment_design")
    assert after.config_snapshot["inputs"]["chosen_findings"] == [chosen]

    await flow.finish(run, "experiment_design")
    execution.extra_artifacts = [(PLATFORM_EXPERIMENT_RESULT, blob({"results": []}))]
    execution.primary_content = blob(BUNDLE)  # the confirm round names no finding of its own
    await flow.finish(run, "execution")

    assert await send_back_to_design() == [chosen]


async def test_a_manuscript_asked_on_a_package_that_changed_is_refused(flow):
    source = await flow.start("research")
    await flow.through_execution(source)
    read_before = await flow.package(source)
    execution = await flow.newest(source, "execution")
    await add_artifact(flow.harness, source, execution.id, "results.md", b"# Results\n")
    package_hash = await flow.package(source)
    assert package_hash != read_before

    refused = await flow.manuscript(source, read_before)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "PACKAGE_CHANGED"
    async with flow.harness.factory() as db:
        runs = await db.scalars(
            select(ResearchRun).where(ResearchRun.project_id == UUID(flow.project["id"]))
        )
        assert [r.id for r in runs] == [UUID(source)]
    assert len(flow.fakes["writing"].requests) == 0

    accepted = await flow.manuscript(source, package_hash)
    assert accepted.status_code == 201, accepted.text
    assert len(flow.fakes["writing"].requests) == 1


# --- the researcher's reply that selects a locked answer of a conditional finding --------------


def _answer(experiment_id: str, premise: str, estimate: float) -> dict:
    return {
        "premise": premise,
        "experiment_id": experiment_id,
        "verdict": "supported",
        "claim": "supported",
        "estimate": estimate,
        "ci_low": estimate - 0.1,
        "ci_high": estimate + 0.1,
        "rows": 10,
    }


CONDITIONAL = {
    **BUNDLE,
    "findings": [
        {
            "hypothesis_id": "H1",
            "question": "Does study time affect exam performance?",
            "question_by": "researcher",
            "claim": "conditional",
            "next_step": "confirm_order",
            "answers": [
                _answer("H1-main", "the planned set", 0.0),
                {**_answer("H1-fork", "sleep recorded before hours", 0.5), "columns": ["sleep"]},
            ],
            "decisive": {
                "question": "Was sleep recorded before hours?",
                "columns": ["sleep"],
                "replies": [
                    {"reply": "before", "words": "sleep was recorded before", "selects": "H1-fork"},
                    {"reply": "after", "words": "sleep was recorded after", "selects": None},
                ],
            },
        },
        {
            # two open columns asked one at a time; one order was not locked
            "hypothesis_id": "H2",
            "question": "Does study time affect exam performance?",
            "question_by": "researcher",
            "claim": "conditional",
            "next_step": "confirm_order",
            "answers": [
                _answer("H2-main", "the planned set", 0.0),
                {**_answer("H2-fork-a", "a added", 0.5), "columns": ["a"]},
                {**_answer("H2-fork-ab", "a and b added", 0.9), "columns": ["a", "b"]},
            ],
            "decisive": {
                "question": "Was a, b recorded before hours?",
                "columns": ["a", "b"],
                "replies": [
                    {"reply": "before", "words": "a, b were recorded before", "selects": None},
                    {"reply": "after", "words": "a, b were recorded after", "selects": None},
                ],
            },
            "questions": [
                {"column": "a", "question": "Was a recorded before hours?", "expected": "before"},
                {"column": "b", "question": "Was b recorded before hours?", "expected": "before"},
            ],
            "combinations": [
                {
                    "order": {"a": "before", "b": "before"},
                    "selects": "H2-fork-ab",
                    "expected": True,
                },
                {"order": {"a": "before", "b": "after"}, "selects": "H2-fork-a"},
                {"order": {"a": "after", "b": "before"}, "missing": "no program adjusting for b"},
                {"order": {"a": "after", "b": "after"}, "selects": "H2-main"},
            ],
        },
    ],
}


async def manifest_of(flow, run_id) -> dict:
    response = await flow.client.get(flow.url(run_id, "/research-package"))
    assert response.status_code == 200, response.text
    return response.json()["data"]


def selected(manifest: dict, hypothesis_id: str) -> list[dict]:
    """The selection records in force the manifest lists for one hypothesis."""
    return [
        d
        for d in manifest["decisions"]
        if d.get("record_kind") == "answer_selected" and d.get("subject") == hypothesis_id
    ]


async def premises_sent(flow, run_id) -> list[dict]:
    """The settled premises in the project views the first stage of ``run_id`` was given."""
    request = next(
        r for r in reversed(flow.fakes["dataset"].requests) if r.platform_run_id == run_id
    )
    (ref,) = [a for a in request.inputs.artifacts if a.schema_id == PROJECT_VIEWS]
    async with flow.harness.factory() as db:
        artifact = await db.get(RunArtifact, UUID(ref.artifact_id))
        store = flow.harness.app.state.file_store
        body = b"".join([c async for c in store.open(artifact.storage_key)])
    return json.loads(body).get("premises", [])


async def test_two_visits_a_settled_order_carries_to_the_next_run_and_back_to_the_earlier_one(
    flow,
):
    """Visit one ends with a conditional finding and the researcher's selection. Visit two, on
    the same file, starts from that order as the researcher's record, and its package reads the
    finding settled; an order settled in visit two settles visit one's finding too, with no new
    computation. An order holds for the exposure it was settled against: both hypotheses here
    are about ``hours``."""
    second_hypothesis = {
        "id": "H2",
        "statement": "More hours go with higher scores, adjusted.",
        "program": {"experiment_id": "H2-main", "exposure": ["hours"], "outcome": ["score"]},
        "decision_rule": {"sesoi": 1.0, "direction": "> 0"},
    }
    plan = {"hypotheses": [*PLAN["hypotheses"], second_hypothesis]}
    flow.fakes["experiment_design"].primary_content = blob(plan)
    flow.fakes["execution"].primary_content = blob(CONDITIONAL)
    first = await flow.start("research")
    await flow.through_execution(first)
    selection = await flow.client.post(
        flow.url(first, "/research-package/selection"),
        json={"package_hash": await flow.package(first), "hypothesis_id": "H1", "reply": "before"},
        headers=flow.headers,
    )
    assert selection.status_code == 201, selection.text

    second = await flow.visit_again(first)
    (carried,) = await premises_sent(flow, second)
    record = carried["record"]
    assert (record["kind"], record["subject"], record["value"]) == (
        "column_time",
        "sleep",
        "before",
    )
    assert (record["by"], record["status"], carried["run_id"]) == ("researcher", "confirmed", first)
    assert carried["exposure"] == ["hours"]
    assert record["evidence_refs"][0] == f"carried:{first}:{carried['record_id']}"

    await flow.through_execution(second)
    (in_force,) = selected(await manifest_of(flow, second), "H1")
    assert in_force["value"]["experiment_id"] == "H1-fork"
    assert in_force["evidence_refs"] == [record["evidence_refs"][0]]
    assert not selected(await manifest_of(flow, second), "H2")

    async def artifacts_of(run_id):
        async with flow.harness.factory() as db:
            rows = await db.scalars(
                select(RunArtifact.id).where(RunArtifact.run_id == UUID(run_id))
            )
            return len(list(rows))

    before, requests = await artifacts_of(first), len(flow.fakes["execution"].requests)
    earlier_hash = await flow.package(first)
    replies = await flow.client.post(
        flow.url(second, "/research-package/selection"),
        json={
            "package_hash": await flow.package(second),
            "hypothesis_id": "H2",
            "replies": {"a": "before", "b": "after"},
        },
        headers=flow.headers,
    )
    assert replies.status_code == 201, replies.text
    revisited = await manifest_of(flow, first)
    (h2,) = selected(revisited, "H2")
    assert h2["value"]["experiment_id"] == "H2-fork-a"
    assert all(ref.startswith(f"carried:{second}:") for ref in h2["evidence_refs"])
    assert revisited["package_hash"] != earlier_hash
    assert await artifacts_of(first) == before
    assert len(flow.fakes["execution"].requests) == requests


async def test_a_reply_posted_to_selection_marks_a_locked_answer_and_computes_nothing(flow):
    flow.fakes["execution"].primary_content = blob(CONDITIONAL)
    source = await flow.start("research")
    await flow.through_execution(source)
    package_hash = await flow.package(source)
    url = flow.url(source, "/research-package/selection")

    async def post(**body):
        now = await flow.package(source)
        payload = {"package_hash": now, "hypothesis_id": "H1", "reply": "before"} | body
        return await flow.client.post(url, json=payload, headers=flow.headers)

    async def counts():
        async with flow.harness.factory() as db:
            artifacts = await db.scalars(
                select(RunArtifact.id).where(RunArtifact.run_id == UUID(source))
            )
            stages = await db.scalars(
                select(StageRun.id).where(StageRun.research_run_id == UUID(source))
            )
            return len(list(artifacts)), len(list(stages))

    before = await counts()
    requests = {key: len(fake.requests) for key, fake in flow.fakes.items()}

    changed = await post(package_hash="0" * 64)
    assert changed.status_code == 409 and changed.json()["error"]["code"] == "PACKAGE_CHANGED"
    unheld = await post(reply="after")
    assert unheld.status_code == 422 and unheld.json()["error"]["code"] == "NO_LOCKED_ANSWER"
    missing = await post(hypothesis_id="H9")
    assert missing.status_code == 404

    selected = await post()
    assert selected.status_code == 201, selected.text
    finding = selected.json()["data"]
    assert {a["experiment_id"]: a["selected"] for a in finding["answers"]} == {
        "H1-main": False,
        "H1-fork": True,
    }
    record = finding["selection"]
    assert (record["kind"], record["subject"], record["by"], record["status"]) == (
        "answer_selected",
        "H1",
        "researcher",
        "confirmed",
    )
    assert record["value"] == {"experiment_id": "H1-fork", "columns": ["sleep"], "order": "before"}
    # the manifest follows the selection: its record is a decision, its question is no longer open
    settled = await manifest_of(flow, source)
    assert settled["package_hash"] != package_hash
    assert [d["value"] for d in settled["decisions"] if d.get("subject") == "H1"] == [
        record["value"]
    ]
    assert not [q for q in settled["open_questions"] if "Was sleep recorded" in q["question"]]
    again = await post()  # the same reply once more
    assert again.status_code == 409 and again.json()["error"]["code"] == "ALREADY_SELECTED"

    async with flow.harness.factory() as db:
        stored = list(
            await db.scalars(
                select(StageDecision)
                .join(StageRun, StageRun.id == StageDecision.stage_run_id)
                .where(
                    StageRun.research_run_id == UUID(source),
                    StageDecision.gate_id == "answer_selected:H1",
                )
            )
        )
    assert [(s.actor, s.payload["answer_selected"]) for s in stored] == [("user", record)]

    # one reply per column: an unknown order or an order no program computed selects nothing;
    # a computed order selects its answer
    async def per_column(**replies):
        return await post(hypothesis_id="H2", reply=None, replies=replies)

    for replies in ({"a": "before", "b": "unknown"}, {"a": "after", "b": "before"}):
        refused = await per_column(**replies)
        assert refused.status_code == 422, replies
        assert refused.json()["error"]["code"] == "NO_LOCKED_ANSWER"
    chosen = await per_column(a="before", b="after")
    assert chosen.status_code == 201, chosen.text
    picked = chosen.json()["data"]
    assert [a["experiment_id"] for a in picked["answers"] if a["selected"]] == ["H2-fork-a"]
    assert picked["selection"]["value"] == {
        "experiment_id": "H2-fork-a",
        "columns": ["a", "b"],
        "order": {"a": "before", "b": "after"},
    }
    # a different reply supersedes the stored one, and both are kept
    first_reading = await manifest_of(flow, source)
    changed = await per_column(a="before", b="before")
    assert changed.status_code == 201, changed.text
    assert changed.json()["data"]["selection"]["value"]["experiment_id"] == "H2-fork-ab"
    now = await manifest_of(flow, source)
    assert now["package_hash"] != first_reading["package_hash"]
    assert [d["value"]["experiment_id"] for d in now["decisions"] if d.get("subject") == "H2"] == [
        "H2-fork-ab"
    ]
    async with flow.harness.factory() as db:
        kept = await db.scalars(
            select(StageDecision.payload)
            .join(StageRun, StageRun.id == StageDecision.stage_run_id)
            .where(
                StageRun.research_run_id == UUID(source),
                StageDecision.gate_id.like("answer_selected:H2%"),
            )
            .order_by(StageDecision.decided_at)
        )
        assert [p["answer_selected"]["value"]["experiment_id"] for p in kept] == [
            "H2-fork-a",
            "H2-fork-ab",
        ]
    assert await counts() == before
    assert {key: len(fake.requests) for key, fake in flow.fakes.items()} == requests
    assert await flow.run_status(source) == "completed"


def _selection(gate: str, experiment_id: str, at: str) -> dict:
    return {
        "id": gate,
        "kind": "answer_selected",
        "subject": "H1",
        "value": {"experiment_id": experiment_id, "columns": ["sleep"], "order": "before"},
        "by": "researcher",
        "reason": "the order the researcher gave",
        "answer_ref": gate,
        "status": "confirmed",
        "stage": "platform",
        "at": at,
    }


@pytest.mark.asyncio
async def test_a_last_delivered_package_is_read_under_the_answers_of_its_own_round(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        first_design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        first = await add_stage(harness, run["id"], "execution", "execution")
        for stage, name, body, schema in (
            (first_design, "plan.json", PLAN, PLAN_SCHEMA),
            (first, "bundle.json", CONDITIONAL, BUNDLE_SCHEMA),
            (first, "result.json", RESULT_PACKAGE, PLATFORM_EXPERIMENT_RESULT),
        ):
            await add_artifact(
                harness, run["id"], stage, name, blob(body), version=1, schema_id=schema
            )
        # a later round ends with no result package, and the researcher answered again in it
        later_design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        later = await add_stage(harness, run["id"], "execution", "execution")
        for stage, name, body, schema in (
            (later_design, "plan.json", PLAN, PLAN_SCHEMA),
            (later, "bundle.json", CONDITIONAL, BUNDLE_SCHEMA),
        ):
            await add_artifact(
                harness, run["id"], stage, name, blob(body), version=1, schema_id=schema
            )
        async with harness.factory() as db:
            for stage_id, status, iteration in (
                (first_design, "SUPERSEDED", 2),
                (first, "SUPERSEDED", 2),
                (later_design, "ACCEPTED", 3),
                (later, "ACCEPTED", 3),
            ):
                row = await db.get(StageRun, stage_id)
                row.status, row.iteration = status, iteration
            for stage_id, experiment_id, at in (
                (first, "H1-fork", "2026-01-01T00:00:00+00:00"),
                (later, "H1-main", "2026-01-02T00:00:00+00:00"),
            ):
                gate = f"answer_selected:H1#{experiment_id}"
                db.add(
                    StageDecision(
                        stage_run_id=stage_id,
                        gate_id=gate,
                        action="answer_gate",
                        actor="user",
                        status="applied",
                        payload={"answer_selected": _selection(gate, experiment_id, at)},
                    )
                )
            await db.commit()

        package = (await client.get(base)).json()["data"]

        # the package is the one delivered in round 2: only the answer given then is in force
        found = [
            d["value"]["experiment_id"]
            for d in package["decisions"]
            if d.get("record_kind") == "answer_selected" and d.get("subject") == "H1"
        ]
        assert found == ["H1-fork"]


@pytest.mark.asyncio
async def test_a_send_back_carries_findings_when_none_were_sent_and_none_when_they_were_cleared(
    flow,
):
    chosen = {"node_id": "n02", "hypothesis_id": "H1", "line": "H1: the planned analysis"}
    execution = flow.fakes["execution"]
    execution.extra_artifacts = []
    execution.primary_content = blob({**BUNDLE, "chosen_findings": [chosen]})
    await flow.harness.set_platform(max_iterations=5)  # three send-backs below
    run = await flow.start("research")
    await flow.through_execution(run)

    async def send_back_to_design():
        sender = await flow.newest(run, "execution")
        response = await flow.client.post(
            flow.url(run, f"/stages/{sender.id}/send-back"),
            json={"target_stage_key": "experiment_design", "note": "again", "artifact_ids": []},
            headers=flow.headers,
        )
        assert response.status_code == 200, response.text
        design = await flow.newest(run, "experiment_design")
        return design.config_snapshot["inputs"]["chosen_findings"]

    assert await send_back_to_design() == [chosen]
    await flow.finish(run, "experiment_design")
    # a round that sent no selection goes on with the findings it confirmed (positive control)
    execution.extra_artifacts = [(PLATFORM_EXPERIMENT_RESULT, blob({"results": []}))]
    execution.primary_content = blob(BUNDLE)
    await flow.finish(run, "execution")
    assert await send_back_to_design() == [chosen]
    await flow.finish(run, "experiment_design")
    # a round whose researcher cleared the selection sent an empty one: nothing is carried
    execution.primary_content = blob({**BUNDLE, "chosen_findings": []})
    await flow.finish(run, "execution")
    assert await send_back_to_design() == []


STORY = {
    "stage": "execution",
    "overview": "The run computed an estimate.",
    "steps": [{"key": "results", "title": "Results"}],
    "facts": [{"key": "rows.used", "label": "Rows used", "value": 120, "source": "plan"}],
    "figures": [
        {
            "kind": "effect",
            "caption": "The estimate from {{rows.used}} rows",
            "data": {},
            "step": "results",
            "id": "effect",
            "chart": "interval",
            "rows": [{"label": "=H1", "value": 2.0, "low": 1.0, "high": 3.0}],
            "rows_label": "confirmation",
        },
        {"kind": "older", "caption": "A figure saved without rows", "data": {}},
    ],
    "tables": [
        {
            "step": "results",
            "id": "estimates",
            "caption": "Estimates from {{rows.used}} rows",
            "columns": ["analysis", "estimate"],
            "rows": [["=H1", -2.0]],
        }
    ],
}


@pytest.mark.asyncio
async def test_a_stage_story_is_served_as_steps_figures_and_files_to_members_only(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        assert (await client.get(f"{base}/stories")).json()["data"]["stages"] == []
        assert (await client.get(f"{base}/stories/execution")).status_code == 404

        execution = await add_stage(harness, run["id"], "execution", "execution")
        await add_artifact(
            harness,
            run["id"],
            execution,
            "story.json",
            blob(STORY),
            version=1,
            schema_id="stage.story/v1",
        )
        listed = (await client.get(f"{base}/stories")).json()["data"]["stages"]
        assert [(s["stage"], s["choice"]) for s in listed] == [("execution", "none")]

        view = (await client.get(f"{base}/stories/execution")).json()["data"]
        results, other = view["steps"]
        step = await client.get(f"{base}/stories/execution/steps/results")
        assert step.json()["data"] == results
        (figure,) = results["figures"]
        assert figure["caption"] == "The estimate from 120 rows"
        assert [(n["number"], bool(n["reason"])) for n in view["not_drawn"]] == [(2, True)]
        assert other["figures"][0]["files"] == {}

        figures = f"{base}/stories/execution/figures"
        svg = await client.get(f"{figures}/{figure['files']['svg']}")
        assert svg.headers["content-type"].startswith("image/svg+xml") and b"<svg" in svg.content
        png = await client.get(f"{figures}/{figure['files']['png']}")
        assert png.content.startswith(b"\x89PNG")
        # a cell a spreadsheet would run as a formula leaves as text; a negative number stays one
        table = await client.get(f"{base}/stories/execution/tables/estimates.csv")
        assert table.text.splitlines() == ["analysis,estimate", "'=H1,-2.0"]
        page = await client.get(f"{base}/stories/execution/report")
        assert page.headers["content-type"].startswith("text/html")
        export = await client.get(f"{base}/stories/execution/export")
        assert set(zipfile.ZipFile(io.BytesIO(export.content)).namelist()) == {
            "report.html",
            "figures/effect.svg",
            "figures/effect.png",
            "figures/effect.csv",
            "tables/estimates.csv",
        }
        assert (await client.get(f"{figures}/absent.svg")).status_code == 404

    async with harness.client() as stranger:
        await login(harness, stranger, uid="stranger", email="stranger@example.com")
        for path in ("stories", "stories/execution", "stories/execution/figures/effect.svg"):
            assert (await stranger.get(f"{base}/{path}")).status_code in (403, 404)


async def hand_over(
    harness: Harness, run_id: str, stage_key: str, iteration: int, objects: dict
) -> None:
    """An accepted stage run holding ``objects`` by schema id; an earlier accepted run of the
    stage is superseded, as a send-back leaves it."""
    async with harness.factory() as db:
        for earlier in await db.scalars(
            select(StageRun).where(
                StageRun.research_run_id == UUID(run_id),
                StageRun.stage_key == stage_key,
                StageRun.status == "ACCEPTED",
            )
        ):
            earlier.status = "SUPERSEDED"
        stage = StageRun(
            research_run_id=UUID(run_id),
            stage_key=stage_key,
            engine_key=stage_key,
            status="ACCEPTED",
            iteration=iteration,
        )
        db.add(stage)
        await db.commit()
    for schema, body in objects.items():
        name = schema.replace("/", ".") + ".json"
        await add_artifact(
            harness, run_id, stage.id, name, blob(body), version=iteration, schema_id=schema
        )


def published(*found: ErpSection) -> list[dict]:
    return [s.model_dump(mode="json") for s in found]


def on(*found: ErpSection) -> dict[str, str]:
    return {section_key(s.key): s.sha256 for s in found}


@pytest.mark.asyncio
async def test_the_result_package_names_what_is_missing_or_stale_and_supersedes_its_version(
    harness: Harness, tmp_path
) -> None:
    data = ErpSection.build("data_intelligence", {"variables": ["hours"]})
    origin = ErpSection.build("provenance", {"sources": []})
    foundation = ErpSection.build("scientific_foundation", {"hypotheses": []}, on(data))
    protocol = ErpSection.build("protocol", {"row_mode": "confirm"}, on(data, foundation))
    design = ErpSection.build("design", {"family": 1}, on(data, foundation))
    story = {
        "stage": "dataset",
        "steps": [{"key": "profile", "title": "Profile"}],
        "figures": [
            {
                "kind": "profile",
                "caption": "Rows by group",
                "shows": "the groups are uneven",
                "data": {},
                "step": "profile",
                "id": "groups",
                "chart": "bar",
                "rows": [{"label": "a", "value": 3}, {"label": "b", "value": 7}],
            }
        ],
    }
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package/erp"
        assert (await client.get(base)).status_code == 404

        async def read(path: str = "") -> tuple[dict, dict]:
            top = (await client.get(f"{base}{path}")).json()["data"]
            return top, {s["key"]: s for s in top.get("sections", [])}

        await hand_over(
            harness,
            run["id"],
            "dataset",
            1,
            {
                "dataset.snapshot/v1": {"erp_sections": published(data, origin)},
                "stage.story/v1": story,
            },
        )
        await hand_over(
            harness,
            run["id"],
            "hypothesis",
            1,
            {"hypothesis.set/v1": {"erp_sections": published(foundation)}},
        )
        top, held = await read()
        assert (top["status"], top["version"], top["supersedes_version"]) == ("partial", 1, None)
        assert held["scientific_foundation"]["state"] == "present"
        for key in ("protocol", "results"):
            assert held[key]["state"] == "missing" and held[key]["reason"], held[key]
        (figure,) = top["key_figures"]
        marks = figure["spec"]["data"]["values"]
        assert [(m["item_id"], m["value"]) for m in marks] == [
            ("dataset/groups/0", 3),
            ("dataset/groups/1", 7),
        ]

        finding = ResearchFinding(
            hypothesis_id="H1",
            question="Do more hours go with higher scores?",
            question_by="researcher",
            claim="inconclusive",
            answers=[
                FindingAnswer(
                    premise="the plan",
                    experiment_id="H1-main",
                    verdict="supported",
                    claim="inconclusive",
                    estimate=2.0,
                    ci_low=1.0,
                    ci_high=3.0,
                    rows=10,
                )
            ],
        )
        own = ErpSection.build("results", {"verdicts": []}, on(protocol, design, data))
        rest = [ErpSection.build(k, {}, on(protocol)) for k in ("figures", "quality")]
        await hand_over(
            harness,
            run["id"],
            "experiment_design",
            1,
            {
                "experiment_design.plan/v1": PLAN,
                "experiment_design.lock/v1": {"erp_sections": published(protocol, design)},
            },
        )
        await hand_over(
            harness,
            run["id"],
            "execution",
            1,
            {
                "execution.bundle/v1": {**BUNDLE, "findings": [finding.model_dump(mode="json")]},
                "platform.experiment_result/v1": {"sections": published(own, *rest)},
            },
        )
        top, held = await read()
        assert (top["status"], top["version"]) == ("complete", 1), held
        (card,) = top["answers"]
        number = card["key_number"]
        assert (number["value"], number["low"], number["high"], number["rows"]) == (2, 1, 3, 10)
        # execution, verdict and claim stay apart: a rule that reads supported does not raise
        # the claim
        assert card["codes"] == {
            "execution_status": "computed",
            "verdict": "supported",
            "claim": "inconclusive",
        }
        assert card["states"]["verdict"] != card["states"]["claim"].lower()

        corrected = ErpSection.build("data_intelligence", {"variables": ["hours", "age"]})
        await hand_over(
            harness,
            run["id"],
            "dataset",
            2,
            {
                "dataset.snapshot/v1": {"erp_sections": published(corrected, origin)},
                "stage.story/v1": story,
            },
        )
        top, held = await read()
        assert (top["status"], top["version"], top["supersedes_version"]) == ("partial", 2, 1)
        assert top["change_notes"] and held["data_intelligence"]["change_note"] == "variables"
        assert held["provenance"]["state"] == "present"
        for key in ("scientific_foundation", "protocol", "design", "results"):
            assert held[key]["state"] == "stale" and held[key]["reason"], held[key]
        # the change reached a locked protocol: it is a deviation the claim shows
        assert held["protocol"]["deviation"] in top["answers"][0]["limits"]
        assert held["protocol"]["deviation"] and not held["scientific_foundation"]["deviation"]

        async with harness.factory() as db:
            db.add(
                StageRun(
                    research_run_id=UUID(run["id"]),
                    stage_key="hypothesis",
                    engine_key="hypothesis",
                    status="RUNNING",
                    iteration=2,
                )
            )
            await db.commit()
        _, held = await read()
        assert held["scientific_foundation"]["state"] == "under_reassessment"
        whole = (await client.get(f"{base}/full")).json()["data"]
        assert [k["kind"] for k in whole["reproducibility"]] == [
            "analysis",
            "presentation",
            "independent_verification",
        ]
        assert (await client.get(f"{base}/report")).headers["content-type"].startswith("text/html")
        export = await client.get(f"{base}/export")
        zipfile.ZipFile(io.BytesIO(export.content)).extractall(tmp_path)
        rebuild = tmp_path / "reproducibility" / "presentation" / "rebuild.py"
        subprocess.run([sys.executable, str(rebuild)], check=True, capture_output=True)
        assert (rebuild.parent / "rebuilt" / "figures" / "dataset" / "groups.svg").is_file()

    async with harness.client() as stranger:
        await login(harness, stranger, uid="stranger", email="stranger@example.com")
        for path in ("", "/full", "/export"):
            assert (await stranger.get(f"{base}{path}")).status_code in (403, 404)
