"""A dataset stage run gets the confirmations an earlier run of the same project recorded on a
file with the same sha256; a run on another file, or of another project, gets none."""

from uuid import uuid4

import pytest
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot

from management.datasets.models import Dataset, DatasetVersion
from management.identity.models import DEFAULT_TENANT_ID, User
from management.infra.file_store import put_json
from management.projects.models import Project
from management.research.jobs.prior_confirmations import (
    DATASET_ENGINE_KEY,
    prior_confirmations,
)
from management.research.models import ResearchRun, RunArtifact, StageRun
from tests.helpers.research import open_pipeline

FILE_SHA = "f" * 64

CONFIRMED = {
    "kind": "key_meaning",
    "column": "ResponseId",
    "answer": {"meaning": "one id per respondent"},
    "sha256": FILE_SHA,
    "at": "2026-11-01",
    "earlier": False,
}


async def version_of(db, run, sha: str = FILE_SHA, content: str | None = None) -> DatasetVersion:
    dataset = Dataset(
        project_id=run.project_id, name=f"d-{uuid4()}", created_by_user_id=run.created_by_user_id
    )
    db.add(dataset)
    await db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_number=1,
        storage_key=f"k-{uuid4()}",
        original_filename="d.csv",
        size_bytes=1,
        sha256=sha,
        content_sha256=content,
        row_count=1,
        column_names=["a"],
        source_type="upload",
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    return version


async def run_with_snapshot(
    harness, db, source, *, project_id=None, owner=None, sha=FILE_SHA, content=None
) -> ResearchRun:
    """A completed run with an accepted dataset stage whose snapshot holds one confirmation."""
    run = ResearchRun(
        project_id=project_id or source.project_id,
        created_by_user_id=owner or source.created_by_user_id,
        research_case=source.research_case,
        status="completed",
        pipeline_key="default",
        token_budget=1,
    )
    db.add(run)
    await db.flush()
    run.dataset_version_id = (await version_of(db, run, sha, content)).id
    stage = StageRun(
        research_run_id=run.id,
        stage_key=DATASET_ENGINE_KEY,
        engine_key=DATASET_ENGINE_KEY,
        status="ACCEPTED",
    )
    db.add(stage)
    await db.flush()
    body = DatasetSnapshot(id="dataset-snapshot", version=1, confirmations=[CONFIRMED])
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, body.model_dump(mode="json"))
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=HANDOFF_SCHEMAS[DatasetSnapshot],
            version=1,
            kind="other",
            filename="snapshot.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    await db.flush()
    return run


@pytest.fixture
async def world(tmp_path):
    async with open_pipeline(tmp_path) as (harness, db, current, _stage, fakes):
        yield harness, db, current, fakes


async def test_a_run_on_the_same_file_of_the_project_gets_the_earlier_confirmations(world):
    harness, db, current, _ = world
    earlier = await run_with_snapshot(harness, db, current)
    current.dataset_version_id = (await version_of(db, current)).id
    await db.flush()
    assert await prior_confirmations(db, harness.app.state, current) == [
        {**CONFIRMED, "from_run_id": str(earlier.id)}
    ]


async def test_the_same_data_saved_again_matches_and_another_researchers_answers_do_not(world):
    harness, db, current, _ = world
    stranger = User(email=f"s-{uuid4()}@example.com", email_normalized=f"s-{uuid4()}@example.com")
    db.add(stranger)
    await db.flush()
    content = "c" * 64
    mine = await run_with_snapshot(harness, db, current, sha="a" * 64, content=content)
    await run_with_snapshot(harness, db, current, owner=stranger.id, sha="b" * 64, content=content)
    current.dataset_version_id = (await version_of(db, current, "d" * 64, content)).id
    await db.flush()
    assert await prior_confirmations(db, harness.app.state, current) == [
        {**CONFIRMED, "sha256": "d" * 64, "from_run_id": str(mine.id)}
    ]


async def test_a_run_of_another_project_on_the_same_file_gets_none(world):
    harness, db, current, _ = world
    other = Project(
        name=f"p-{uuid4()}", owner_user_id=current.created_by_user_id, tenant_id=DEFAULT_TENANT_ID
    )
    db.add(other)
    await db.flush()
    await run_with_snapshot(harness, db, current, project_id=other.id)
    current.dataset_version_id = (await version_of(db, current)).id
    await db.flush()
    assert await prior_confirmations(db, harness.app.state, current) == []
