"""Only the hypothesis stage may ask for the exposure scan of the exploration rows before unseal."""

import io
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import iter_file
from management.research.jobs.envelope_models import EnvelopeUnseal
from tests.helpers.research import open_pipeline

ENGINE_KEY = {"X-Service-Key": "test-service-key"}
SHA = "a" * 64
#: A stage of the test pipeline other than the hypothesis stage.
OTHER = "experiment_design"
SCAN = {"op": "exposure_scan", "args": {"outcomes": ["y"], "exposures": ["x"]}}


@pytest.fixture
async def stored(tmp_path):
    """A stage run whose run uses a stored dataset version."""
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _):
        key = f"projects/{run.project_id}/datasets/x/{uuid4()}/original.csv"
        file = await harness.app.state.file_store.put(key, iter_file(io.BytesIO(b"a,b\n1,2\n")))
        dataset = Dataset(
            project_id=run.project_id, name="d", created_by_user_id=run.created_by_user_id
        )
        db.add(dataset)
        await db.flush()
        version = DatasetVersion(
            dataset_id=dataset.id,
            version_number=1,
            storage_key=key,
            original_filename="d.csv",
            size_bytes=file.size_bytes,
            sha256=file.sha256,
            row_count=1,
            column_names=["a", "b"],
            source_type="upload",
            created_by_user_id=run.created_by_user_id,
        )
        db.add(version)
        await db.flush()
        run.dataset_version_id = version.id
        await db.commit()
        yield harness, db, stage, version


async def submit(world, engine: str, calls: list[dict], unsealed: bool = False):
    harness, db, stage, version = world
    stage.engine_key = engine
    await db.commit()
    body = {
        "kind": "table",
        "dataset_version_id": str(version.id),
        "snapshot_sha256": SHA,
        "table": {"filename": "d.csv", "calls": calls, "unsealed": unsealed},
    }
    path = f"/api/v1/internal/engines/{engine}/runs/{stage.id}/jobs"
    async with harness.client() as client:
        return await client.post(path, json=body, headers=ENGINE_KEY)


async def test_the_hypothesis_stage_may_scan_the_exploration_rows_before_unseal(stored):
    sent = await submit(stored, "hypothesis", [SCAN])
    assert sent.status_code == 201, sent.text


async def test_another_stage_asking_for_the_scan_before_unseal_is_refused(stored):
    sent = await submit(stored, OTHER, [SCAN])
    assert sent.status_code == 403
    assert sent.json()["code"] == "SCAN_NOT_ALLOWED"
    assert OTHER in sent.json()["message"]


async def test_the_refusal_follows_the_scan_not_the_stage_so_other_calls_pass(stored):
    sent = await submit(stored, OTHER, [{"op": "hash"}])  # positive control
    assert sent.status_code == 201, sent.text


async def test_the_engine_claiming_unsealed_before_any_unseal_is_still_refused(stored):
    sent = await submit(stored, OTHER, [SCAN], unsealed=True)
    assert sent.status_code == 403
    assert sent.json()["code"] == "SCAN_NOT_ALLOWED"


async def test_after_a_real_unseal_any_stage_may_scan(stored):
    harness, db, stage, _ = stored
    now = datetime.now(UTC)
    db.add(
        EnvelopeUnseal(
            research_run_id=stage.research_run_id,
            lock_id="lock-1",
            unsealed_at=now,
            last_confirmatory_at=now,
            approved_by="user",
        )
    )
    await db.commit()
    sent = await submit(stored, OTHER, [SCAN], unsealed=False)  # the Platform's record decides
    assert sent.status_code == 201, sent.text
