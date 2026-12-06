"""An engine fetches a public dataset file into the run through `dataset-import`."""

import hashlib
from uuid import UUID

import httpx
import pytest
from logos_contract import PLATFORM_DATASET, ArtifactRef, DatasetImport, paths
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.datasets.models import Dataset, DatasetVersion
from management.research.jobs import dataset_import
from management.research.models import RunEvent
from tests.fakes.public_files import FakePublicFiles
from tests.helpers.research import open_pipeline

KEY = {"X-Service-Key": "test-service-key"}
CSV = b"id,score\n1,10\n2,20\n"
FILE_URL = "https://zenodo.org/records/1/files/scores.csv?download=1"


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


def _body(**more) -> dict:
    return (
        DatasetImport(
            source="zenodo",
            record_id="1",
            doi="10.5281/zenodo.1",
            file_url=FILE_URL,
            filename="scores.csv",
            title="Exam scores 2020",
            license="cc-by-4.0",
            citation="Doe (2020). Exam scores.",
            source_url="https://zenodo.org/records/1",
        ).model_dump()
        | more
    )


def _url(stage, engine_key=None) -> str:
    base = paths.PLATFORM_ENGINE_RUN_BASE.format(
        engine_key=engine_key or stage.engine_key, stage_run_id=stage.id
    )
    return "/api/v1" + base + paths.CALLBACK_DATASET_IMPORT  # the dataset-import route


def _serve(harness, respond) -> FakePublicFiles:
    files = FakePublicFiles(respond)
    harness.app.state.public_download_transport = files.transport
    return files


def _resolves_to(*addresses: str):
    async def resolve(host: str) -> list[str]:
        return list(addresses)

    return resolve


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=CSV)


async def _post(harness, stage, **more) -> httpx.Response:
    async with harness.client() as client:
        return await client.post(_url(stage), json=_body(**more), headers=KEY)


async def test_dataset_import_stores_the_file_and_gives_the_run_its_dataset(pipeline):
    harness, db, run, stage, _ = pipeline
    files = _serve(harness, _ok)

    response = await _post(harness, stage)  # dataset-import

    assert response.status_code == 200, response.text
    ref = ArtifactRef.model_validate(response.json())
    assert ref.schema_id == PLATFORM_DATASET and ref.primary
    assert ref.sha256 == hashlib.sha256(CSV).hexdigest()
    assert [str(request.url) for request in files.requests] == [FILE_URL]
    download_path = ref.download_url.split("/api/v1", 1)[1]
    async with harness.client() as client:
        download = await client.get("/api/v1" + download_path, headers=KEY)
    assert download.status_code == 200 and download.content == CSV

    await db.refresh(run)
    assert str(run.dataset_version_id) == ref.artifact_id
    version = await db.get(DatasetVersion, UUID(ref.artifact_id))
    assert version.source_type == "public"
    assert version.created_by_user_id == run.created_by_user_id
    assert version.row_count == 2 and version.column_names == ["id", "score"]
    assert version.source_details == {
        "source": "zenodo",
        "record_id": "1",
        "doi": "10.5281/zenodo.1",
        "source_url": "https://zenodo.org/records/1",
        "license": "cc-by-4.0",
        "citation": "Doe (2020). Exam scores.",
        "file_url": FILE_URL,
        "imported_at": version.source_details["imported_at"],
        # The provenance of the bytes that arrived. This record publishes no digest, so the
        # download had nothing to be held to and says so rather than claiming to be verified.
        "licence_class": "attribution",
        "checksum_state": "unverifiable",
        "published_sha256": None,
        "published_md5": None,
    }
    dataset = await db.get(Dataset, version.dataset_id)
    assert dataset.name == "Exam scores 2020" and dataset.project_id == run.project_id
    event = await db.scalar(
        select(RunEvent).where(RunEvent.run_id == run.id, RunEvent.type == "dataset.imported")
    )
    assert event.payload["dataset_version_id"] == ref.artifact_id
    assert event.stage_run_id == stage.id
    imported = await db.scalar(
        select(AuditEvent).where(
            AuditEvent.action == "run.dataset_imported", AuditEvent.resource_id == str(run.id)
        )
    )
    assert imported.details["record_id"] == "1"
    created = await db.scalar(select(AuditEvent).where(AuditEvent.action == "dataset.created"))
    assert created.details["source_type"] == "public"


async def test_dataset_import_refuses_a_host_that_is_not_listed(pipeline):
    harness, db, run, stage, _ = pipeline
    files = _serve(harness, _ok)
    for url in (
        "https://evil.example.com/scores.csv",
        "http://zenodo.org/scores.csv",
        "https://zenodo.org.evil.example.com/scores.csv",
        "https://zenodo.org@evil.example.com/scores.csv",
    ):
        response = await _post(harness, stage, file_url=url)  # dataset-import
        assert response.status_code == 422, url
        assert response.json()["code"] == "IMPORT_HOST_NOT_ALLOWED"
    unknown = await _post(harness, stage, source="no-such-source")  # dataset-import
    assert unknown.status_code == 422
    assert unknown.json()["code"] == "IMPORT_HOST_NOT_ALLOWED"
    mismatch = await _post(harness, stage, source="openml")  # dataset-import
    assert mismatch.json()["code"] == "IMPORT_HOST_NOT_ALLOWED"
    assert files.requests == []
    await db.refresh(run)
    assert run.dataset_version_id is None


async def test_dataset_import_needs_the_engine_of_the_stage_and_its_key(pipeline):
    harness, _, _, stage, _ = pipeline
    _serve(harness, _ok)
    async with harness.client() as client:
        other_engine = await client.post(
            _url(stage, "experiment_design"), json=_body(), headers=KEY
        )  # dataset-import
        no_key = await client.post(_url(stage), json=_body())  # dataset-import
    assert other_engine.status_code == 404
    assert no_key.status_code == 401


async def test_dataset_import_refuses_a_redirect_to_a_private_address(pipeline, monkeypatch):
    harness, _, _, stage, _ = pipeline
    monkeypatch.setattr(dataset_import, "_addresses", _resolves_to("52.216.1.1", "10.0.0.5"))
    files = _serve(
        harness,
        lambda request: httpx.Response(302, headers={"location": "https://internal.example/x.csv"}),
    )

    response = await _post(harness, stage)  # dataset-import

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_HOST_NOT_ALLOWED"
    assert len(files.requests) == 1


class _Peer:
    """A network stream whose connection went to `address`."""

    def __init__(self, address: str) -> None:
        self.address = address

    def get_extra_info(self, name: str):
        return (self.address, 443) if name == "server_addr" else None


async def test_dataset_import_refuses_a_connection_to_a_private_address(pipeline):
    harness, db, _, stage, _ = pipeline
    files = _serve(
        harness,
        lambda request: httpx.Response(
            200, content=CSV, extensions={"network_stream": _Peer("10.0.0.5")}
        ),
    )

    response = await _post(harness, stage)  # dataset-import

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_HOST_NOT_ALLOWED"
    assert len(files.requests) == 1
    assert (await db.scalars(select(DatasetVersion))).all() == []
