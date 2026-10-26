import hashlib
import io
import json
import zipfile
from uuid import UUID, uuid4

import pytest

from management.datasets.models import DatasetVersion
from management.research.jobs.models import ResearchBundleSeal, ResearchSeal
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
async def test_an_active_run_cannot_be_exported(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "RUN_NOT_CLOSED"


@pytest.mark.asyncio
async def test_a_missing_file_is_marked_and_the_export_still_downloads(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        stage = await add_stage(harness, run["id"], "dataset", "dataset")
        await add_artifact(harness, run["id"], stage, "kept.json", b"{}")
        await add_artifact(harness, run["id"], stage, "gone.json", b"{}", stored=False)
        await report(client, run["id"], status="failed", message="cap reached")

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 200, response.text
        archive, metadata = read_zip(response.content)
        names = [name for name in archive.namelist() if name.startswith("stages/")]
        assert any(name.endswith("/kept.json") for name in names)
        gone = next(
            item
            for item in metadata["@graph"]
            if item["@id"].startswith("stages/") and item["@id"].endswith("/gone.json")
        )
        assert gone["missing"] is True
        assert not any(name.endswith("/gone.json") for name in names)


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


@pytest.mark.asyncio
async def test_a_resumable_budget_exceeded_run_cannot_be_exported(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        async with harness.factory() as db:
            row = await db.get(ResearchRun, UUID(run["id"]))
            row.status = "budget_exceeded"
            row.pipeline_key = "default"
            await db.commit()

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "RUN_NOT_CLOSED"


@pytest.mark.asyncio
async def test_a_run_above_the_size_limit_cannot_be_exported(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("management.research.export.MAX_EXPORT_BYTES", 10)
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        stage = await add_stage(harness, run["id"], "dataset", "dataset")
        await add_artifact(harness, run["id"], stage, "big.json", b"x" * 11)
        await report(client, run["id"], status="completed")

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "EXPORT_TOO_LARGE"


@pytest.mark.asyncio
async def test_a_file_id_is_percent_encoded_and_the_zip_member_is_plain(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        stage = await add_stage(harness, run["id"], "dataset", "dataset")
        await add_artifact(harness, run["id"], stage, "a#1.json", b"{}")
        await report(client, run["id"], status="completed")

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        archive, metadata = read_zip(response.content)
        assert "stages/02-dataset/a#1.json" in archive.namelist()
        ids = [item["@id"] for item in metadata["@graph"] if item.get("@type") == "File"]
        assert ids == ["stages/02-dataset/a%231.json"]


@pytest.mark.asyncio
async def test_the_export_lists_the_bundle_seals_of_the_run(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        stage_id = await add_stage(harness, run["id"], "execution", "execution")
        async with harness.factory() as db:
            seal = ResearchSeal(
                research_run_id=UUID(run["id"]),
                stage_key="experiment_design",
                plan_sha256="a" * 64,
                spec_sha256="b" * 64,
                case_version=1,
                dataset_version_id=UUID(version["id"]),
                snapshot_sha256="c" * 64,
                card_sha256="d" * 64,
                confirmatory=True,
            )
            db.add(seal)
            await db.flush()
            bundle = ResearchBundleSeal(
                seal_id=seal.id,
                stage_run_id=stage_id,
                experiment_id="E1",
                sha256="e" * 64,
                calibration={"experiment_id": "E1", "passed": True, "checks": []},
            )
            db.add(bundle)
            await db.commit()
        await report(client, run["id"], status="completed")

        response = await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/export")

        assert response.status_code == 200, response.text
        _, metadata = read_zip(response.content)
        listed = entity(metadata, f"#bundle-seal-{bundle.id}")
        assert listed["sha256"] == "e" * 64
        assert listed["identifier"] == "E1"
        assert listed["calibration"]["passed"] is True
