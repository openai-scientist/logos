import hashlib
import io
from uuid import uuid4

import pytest

from management.datasets.dataset_ingest import dataset_download_path
from management.datasets.models import Dataset, DatasetClassification, DatasetVersion
from management.infra.file_store import iter_file
from tests.helpers.research import open_pipeline

KEY = {"X-Service-Key": "test-service-key"}
CONTENT = b"\x00sav-bytes"


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


async def _version(db, run, key, filename, size, sha):
    dataset = Dataset(
        project_id=run.project_id, name=uuid4().hex, created_by_user_id=run.created_by_user_id
    )
    db.add(dataset)
    await db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_number=1,
        storage_key=key,
        original_filename=filename,
        size_bytes=size,
        sha256=sha,
        row_count=1,
        column_names=["a"],
        source_type="upload",
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    return version


async def test_engine_downloads_dataset_of_its_run(pipeline):
    harness, db, run, stage, _ = pipeline
    key = f"projects/{run.project_id}/datasets/x/{uuid4()}/original.sav"
    stored = await harness.app.state.file_store.put(key, iter_file(io.BytesIO(CONTENT)))
    version = await _version(db, run, key, "s.sav", stored.size_bytes, stored.sha256)
    other = await _version(db, run, f"unused/{uuid4()}/original.csv", "u.csv", 1, "0" * 64)
    run.dataset_version_id = version.id
    await db.commit()
    assert stored.sha256 == hashlib.sha256(CONTENT).hexdigest()

    url = "/api/v1" + dataset_download_path(stage.engine_key, version.id)
    async with harness.client() as client:
        ok = await client.get(url, headers=KEY)
        assert ok.status_code == 200 and ok.content == CONTENT
        assert ok.headers["content-type"] == "application/x-spss-sav"
        assert "s.sav" in ok.headers["content-disposition"]
        assert (await client.get(url, headers={"X-Service-Key": "wrong"})).status_code == 401
        unused = "/api/v1" + dataset_download_path(stage.engine_key, other.id)
        assert (await client.get(unused, headers=KEY)).status_code == 404
        other_engine = "/api/v1" + dataset_download_path("experiment_design", version.id)
        assert (await client.get(other_engine, headers=KEY)).status_code == 404

        # A confidential dataset leaves only under a data-use grant in force (S3).
        db.add(
            DatasetClassification(
                dataset_id=version.dataset_id,
                project_id=run.project_id,
                level="confidential",
                created_by_user_id=run.created_by_user_id,
            )
        )
        await db.commit()
        denied = await client.get(url, headers=KEY)
        assert (denied.status_code, denied.json()["code"]) == (403, "DATA_USE_DENIED")


async def test_engine_cannot_download_after_its_stage_closed(pipeline):
    harness, db, run, stage, _ = pipeline
    key = f"projects/{run.project_id}/datasets/x/{uuid4()}/original.sav"
    stored = await harness.app.state.file_store.put(key, iter_file(io.BytesIO(CONTENT)))
    version = await _version(db, run, key, "s.sav", stored.size_bytes, stored.sha256)
    run.dataset_version_id = version.id
    url = "/api/v1" + dataset_download_path(stage.engine_key, version.id)
    async with harness.client() as client:
        for status in ("ACCEPTED", "SUPERSEDED", "STOPPED", "FAILED"):
            stage.status = status
            await db.commit()
            assert (await client.get(url, headers=KEY)).status_code == 404, status
        stage.status = "RUNNING"
        await db.commit()
        assert (await client.get(url, headers=KEY)).status_code == 200
