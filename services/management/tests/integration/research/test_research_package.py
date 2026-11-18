import hashlib
import io
import json
import zipfile
from uuid import UUID

import httpx
import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES, PLATFORM_DATASET, PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import DATASET_DATA_CARD, EXPERIMENT_DESIGN_EXPERIMENT_INDEX
from logos_contract.base import REVIEW_FINDINGS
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
            "files/results.md",
            "objects/execution.bundle.v1.json",
            "objects/experiment_design.plan.v1.json",
            "references.bib",
            "report.html",
            "research_package.json",
            "research_report.md",
        ]


# --- a run that ends at Execution, and a manuscript asked for afterwards ----------------------

PLAN_SCHEMA = "experiment_design.plan/v1"
BUNDLE_SCHEMA = "execution.bundle/v1"
RESEARCH = ("dataset", "hypothesis", "experiment_design", "execution")
FLOW_ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"}
    for key in (*RESEARCH, "writing")
}
FLOW_PIPELINES = {
    "research": [{"stage_key": key, "engine": key} for key in RESEARCH],
    "dataset_first": [{"stage_key": key, "engine": key} for key in (*RESEARCH, "writing")],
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
    return fakes


class Flow:
    def __init__(self, harness, client, session, fakes):
        self.harness, self.client, self.session, self.fakes = harness, client, session, fakes
        self.headers = mutation_headers(session["csrf_token"])
        self.projects: dict[str, str] = {}  # run id: project id

    def url(self, run_id, tail=""):
        return f"{PROJECTS}/{self.projects[run_id]}/runs/{run_id}{tail}"

    async def start(self, pipeline):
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
            },
            headers=self.headers,
        )
        assert response.status_code == 201, response.text
        run_id = response.json()["data"]["id"]
        self.projects[run_id] = project["id"]
        return run_id

    async def newest(self, run_id, key):
        async with self.harness.factory() as db:
            return await db.scalar(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key)
                .order_by(StageRun.created_at.desc())
                .limit(1)
            )

    async def finish(self, run_id, key):
        row = await self.newest(run_id, key)
        stage_url = self.url(run_id, f"/stages/{row.id}")
        await self.fakes[key].open_review_gate(row.engine_run_id)
        run = (await self.client.get(self.url(run_id))).json()["data"]
        gate = run["current_stage"]["open_gate"]["gate_id"]
        approved = await self.client.post(
            f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=self.headers
        )
        assert approved.status_code == 200, approved.text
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
        copies = list(
            await db.scalars(select(RunArtifact).where(RunArtifact.run_id == UUID(manuscript)))
        )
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


async def test_a_reply_posted_to_selection_marks_a_locked_answer_and_computes_nothing(flow):
    flow.fakes["execution"].primary_content = blob(CONDITIONAL)
    source = await flow.start("research")
    await flow.through_execution(source)
    package_hash = await flow.package(source)
    url = flow.url(source, "/research-package/selection")

    async def post(**body):
        payload = {"package_hash": package_hash, "hypothesis_id": "H1", "reply": "before"} | body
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
    again = await post()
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
    assert await counts() == before
    assert {key: len(fake.requests) for key, fake in flow.fakes.items()} == requests
    assert await flow.run_status(source) == "completed"
    assert await flow.package(source) == package_hash
