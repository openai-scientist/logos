import hashlib
import io
import json
import zipfile
from uuid import UUID, uuid4

import pytest

from management.datasets.models import DatasetVersion
from management.research.models import ResearchRun, RunArtifact, StageRun
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS
from tests.helpers.research import ready_project, report, start_run

PROFILE = "https://w3id.org/ro/wfrun/process/0.5"


async def put_file(harness: Harness, key: str, body: bytes) -> None:
    async def chunks():
        yield body

    await harness.app.state.file_store.put(key, chunks())


async def add_stage(harness: Harness, run_id: str, stage_key: str, engine_key: str) -> UUID:
    async with harness.factory() as db:
        stage = StageRun(
            research_run_id=UUID(run_id),
            stage_key=stage_key,
            engine_key=engine_key,
            status="ACCEPTED",
        )
        db.add(stage)
        await db.commit()
        return stage.id


async def add_artifact(
    harness: Harness,
    run_id: str,
    stage_id: UUID | None,
    filename: str,
    body: bytes,
    *,
    version: int | None = None,
    schema_id: str | None = None,
    stored: bool = True,
    metadata: dict | None = None,
) -> UUID:
    key = f"projects/test/runs/{run_id}/artifacts/{uuid4().hex}/{filename}"
    if stored:
        await put_file(harness, key, body)
    async with harness.factory() as db:
        artifact = RunArtifact(
            run_id=UUID(run_id),
            stage_run_id=stage_id,
            kind="other",
            filename=filename,
            content_type="application/json",
            storage_key=key,
            size_bytes=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            version=version,
            schema_id=schema_id,
            **({"artifact_metadata": metadata} if metadata is not None else {}),
        )
        db.add(artifact)
        await db.commit()
        return artifact.id


def read_zip(content: bytes) -> tuple[zipfile.ZipFile, dict]:
    archive = zipfile.ZipFile(io.BytesIO(content))
    return archive, json.loads(archive.read("ro-crate-metadata.json"))


def entity(metadata: dict, entity_id: str) -> dict:
    return next(item for item in metadata["@graph"] if item["@id"] == entity_id)


@pytest.mark.asyncio
async def test_a_closed_run_exports_every_file_with_its_hash(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        async with harness.factory() as db:
            row = await db.get(ResearchRun, UUID(run["id"]))
            row.dataset_version_id = UUID(version["id"])
            await db.commit()
        first = await add_stage(harness, run["id"], "dataset", "dataset")
        second = await add_stage(harness, run["id"], "hypothesis", "hypothesis")
        bodies = {
            "a": b'{"rows": 3}',
            "b": b'{"rows": 4}',
            "c": b"# Report\n",
        }
        await add_artifact(
            harness, run["id"], first, "result.json", bodies["a"], version=1, schema_id="x/v1"
        )
        await add_artifact(
            harness, run["id"], first, "result.json", bodies["b"], version=2, schema_id="y/v1"
        )
        await add_artifact(harness, run["id"], second, "report.md", bodies["c"])
        await report(client, run["id"], status="completed")

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/zip"
        assert response.headers["content-disposition"].startswith(
            f'attachment; filename="run-{run["id"]}.zip"'
        )
        archive, metadata = read_zip(response.content)
        assert sorted(archive.namelist()) == [
            "ro-crate-metadata.json",
            "stages/02-dataset/result-2.json",
            "stages/02-dataset/result.json",
            "stages/03-hypothesis/report.md",
        ]
        assert archive.read("stages/02-dataset/result.json") == bodies["a"]
        assert archive.read("stages/02-dataset/result-2.json") == bodies["b"]
        assert archive.read("stages/03-hypothesis/report.md") == bodies["c"]

        assert metadata["@context"] == "https://w3id.org/ro/crate/1.1/context"
        root = entity(metadata, "./")
        assert root["@type"] == "Dataset"
        assert root["conformsTo"] == {"@id": PROFILE}
        assert {part["@id"] for part in root["hasPart"]} == {
            "stages/02-dataset/result.json",
            "stages/02-dataset/result-2.json",
            "stages/03-hypothesis/report.md",
        }
        assert len(root["mentions"]) == 3
        described = entity(metadata, "stages/02-dataset/result.json")
        assert described["@type"] == "File"
        assert described["sha256"] == hashlib.sha256(bodies["a"]).hexdigest()
        assert described["contentSize"] == len(bodies["a"])
        assert described["encodingFormat"] == "application/json"
        assert described["additionalType"] == "x/v1"
        assert "missing" not in described
        action = next(
            item
            for item in metadata["@graph"]
            if item.get("@type") == "CreateAction" and item["name"] == "dataset"
        )
        assert action["instrument"] == {"@id": "#engine-dataset"}
        assert action["actionStatus"] == "CompletedActionStatus"
        assert action["object"] == {"@id": "#input-dataset"}
        assert {item["@id"] for item in action["result"]} == {
            "stages/02-dataset/result.json",
            "stages/02-dataset/result-2.json",
        }
        assert entity(metadata, "#engine-dataset")["@type"] == "SoftwareApplication"

        async with harness.factory() as db:
            dataset = await db.get(DatasetVersion, UUID(version["id"]))
            sha = dataset.sha256
        input_dataset = entity(metadata, "#input-dataset")
        assert input_dataset["sha256"] == sha
        assert input_dataset["identifier"] == version["id"]
        assert not any(name.endswith(".csv") for name in archive.namelist())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "execution", ["none", "waiting", "started", "artifact_without_event", "trace_without_event"]
)
async def test_a_run_that_failed_before_execution_exports_an_accepted_recovery_record(
    harness: Harness,
    execution: str,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
        accepted = await add_stage(harness, run["id"], "dataset", "dataset")
        hypothesis = await add_stage(harness, run["id"], "hypothesis", "hypothesis")
        failed = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        pending = (
            await add_stage(harness, run["id"], "execution", "execution")
            if execution != "none"
            else None
        )
        body = b'{"id": "dataset-snapshot"}'
        artifact = await add_artifact(
            harness,
            run["id"],
            accepted,
            "snapshot.json",
            body,
            schema_id="dataset.snapshot/v1",
            version=2,
        )
        await add_artifact(
            harness,
            run["id"],
            accepted,
            "snapshot.json",
            b'{"id": "older-snapshot"}',
            schema_id="dataset.snapshot/v1",
            version=1,
        )
        missing = await add_artifact(
            harness,
            run["id"],
            hypothesis,
            "hypothesis.json",
            b'{"id": "hypothesis-set"}',
            schema_id="hypothesis.set/v1",
            version=1,
            stored=False,
        )
        await add_artifact(
            harness,
            run["id"],
            failed,
            "draft.json",
            b'{"id": "draft-lock"}',
            schema_id="experiment_design.lock/v1",
            version=1,
        )
        outputs = {
            "artifact_without_event": "execution.bundle/v1",
            "trace_without_event": "execution.session_trace/v1",
        }
        if execution in outputs:
            await add_artifact(
                harness,
                run["id"],
                pending,
                "execution-output.json",
                b'{"id": "execution-output"}',
                schema_id=outputs[execution],
            )
        elif execution == "waiting":
            await add_artifact(
                harness,
                run["id"],
                pending,
                "project-views.json",
                b"{}",
                schema_id="platform.project_views/v1",
            )
        async with harness.factory() as db:
            stage = await db.get(StageRun, failed)
            stage.status = "FAILED"
            row = await db.get(ResearchRun, UUID(run["id"]))
            row.current_stage_key = "experiment_design"
            if pending is not None:
                stage = await db.get(StageRun, pending)
                stage.status = "STOPPED"
                if execution == "started":
                    stage.engine_run_id = "execution-job"
                row.current_stage_key = "execution"
            await db.commit()
        reason = "The Execution handoff requires a Design lock."
        await report(client, run["id"], status="failed", message=reason)

        response = await client.get(f"{base}/artifacts/export")
        assert response.status_code == 200, response.text
        archive, metadata = read_zip(response.content)
        assert (await client.get(f"{base}/research-package")).status_code == 404
        if execution == "started" or execution in outputs:
            assert "research-recovery.json" not in archive.namelist()
            return
        manifest_body = archive.read("research-recovery.json")
        manifest = json.loads(manifest_body)
        assert manifest["schema"] == "platform.research_recovery/v1"
        assert manifest["run_id"] == run["id"]
        assert manifest["run_status"] == "failed"
        assert manifest["stopped_at_stage"] == (
            "experiment_design" if execution == "none" else "execution"
        )
        assert manifest["failure_message"] == reason
        assert manifest["execution_status"] == (
            "not_started" if execution == "none" else "start_unconfirmed"
        )
        members = {member["artifact_id"]: member for member in manifest["accepted_artifacts"]}
        assert set(members) == {str(artifact), str(missing)}
        member = members[str(artifact)]
        assert member["schema"] == "dataset.snapshot/v1"
        assert member["version"] == 2
        assert member["available"]
        assert member["sha256"] == hashlib.sha256(archive.read(member["path"])).hexdigest()
        assert archive.read(member["path"]) == body
        assert not members[str(missing)]["available"]
        assert members[str(missing)]["path"] not in archive.namelist()
        described = entity(metadata, "research-recovery.json")
        assert described["@type"] == "File"
        assert described["sha256"] == hashlib.sha256(manifest_body).hexdigest()


@pytest.mark.asyncio
async def test_an_active_run_cannot_be_exported(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "RUN_NOT_CLOSED"


@pytest.mark.asyncio
async def test_another_projects_user_cannot_export(harness: Harness) -> None:
    async with harness.client() as client, harness.client() as outsider_client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        await report(client, run["id"], status="failed", message="cap reached")

        response = await outsider_client.get(
            f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export"
        )

        assert response.status_code == 404
