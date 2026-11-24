"""Accepting the dataset stage puts the DOI of its snapshot into the case as a data reference, but
only a DOI the researcher confirmed, with a confirmed citation that names a first author and a year;
anything less leaves the case as it was."""

from uuid import uuid4

import pytest
from logos_contract import ResearchCase
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot

from management.infra.file_store import put_json
from management.research.case import add_snapshot_reference, snapshot_source
from management.research.jobs.prior_confirmations import DATASET_ENGINE_KEY
from management.research.models import RunArtifact, StageRun
from tests.helpers.research import open_pipeline

DOI = "10.24432/C5TG6P"
CONFIRMED = {
    "id": "primary",
    "doi": DOI,
    "citation": f"Cortez et al., 2008. Student performance. UCI. https://doi.org/{DOI}",
    "states": {"doi": "confirmed", "citation": "confirmed"},
}


async def accepted_stage(harness, db, run, source) -> StageRun:
    """An accepted dataset stage whose snapshot holds ``source`` as its primary source."""
    stage = StageRun(
        research_run_id=run.id,
        stage_key=DATASET_ENGINE_KEY,
        engine_key=DATASET_ENGINE_KEY,
        status="ACCEPTED",
    )
    db.add(stage)
    await db.flush()
    body = DatasetSnapshot(id="dataset-snapshot", version=1, sources=[source])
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
    return stage


@pytest.fixture
async def world(tmp_path):
    async with open_pipeline(tmp_path) as (harness, db, current, _stage, _fakes):
        yield harness, db, current


@pytest.mark.parametrize(
    ("change", "added"),
    [
        ({}, True),
        # controls: each one condition short of the three
        ({"states": {"doi": "proposed", "citation": "confirmed"}}, False),
        ({"states": {"doi": "confirmed", "citation": "proposed"}}, False),
        ({"citation": f"UCI repository. https://doi.org/{DOI}"}, False),  # no year
        ({"citation": f"2008. Student performance. https://doi.org/{DOI}"}, False),  # no author
    ],
)
async def test_a_confirmed_doi_with_an_author_and_a_year_joins_the_case(world, change, added):
    harness, db, current = world
    stage = await accepted_stage(harness, db, current, {**CONFIRMED, **change})
    for _ in range(2):  # accepting again adds nothing twice
        add_snapshot_reference(current, await snapshot_source(db, harness.app.state, stage))
    references = ResearchCase.model_validate(current.research_case).references
    assert [(r.role, r.doi) for r in references] == ([("data", DOI.lower())] if added else [])
