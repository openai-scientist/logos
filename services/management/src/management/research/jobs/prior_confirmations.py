"""The confirmations an earlier dataset run of the same project recorded on the same file.

A stage cannot see other runs, so the Platform hands a new dataset stage run the answers the
researcher already gave that only confirmed a suggestion (what a word read as missing means, what a
key column means, the numbers of ordered labels): those of the newest accepted dataset snapshot of
each earlier run of the project, started by the same user, whose dataset has the same file sha256
or the same content hash. The newest answer for a suggestion wins. The stage reuses only an answer
whose file and suggestion still match, so data that changed is asked again."""

from typing import Any
from uuid import UUID

from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot
from sqlalchemy import select

from management.datasets.models import DatasetVersion, same_data_as
from management.research.models import ResearchRun, StageRun
from management.research.seal import latest_artifact

DATASET_ENGINE_KEY = "dataset"
SNAPSHOT_SCHEMA = HANDOFF_SCHEMAS[DatasetSnapshot]


async def _confirmations(db, app_state, run_id: UUID) -> list[dict[str, Any]]:
    """The confirmations of the newest accepted dataset snapshot of a run; empty when there is
    none or it cannot be read."""
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run_id,
            StageRun.engine_key == DATASET_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = await latest_artifact(db, stage, SNAPSHOT_SCHEMA) if stage is not None else None
    if artifact is None:
        return []
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        snapshot = DatasetSnapshot.model_validate_json(body)
    except (ValueError, OSError):
        return []
    found = []
    for c in snapshot.confirmations:
        given = c.model_dump(mode="json")
        # the run that gave the answer: a reuse keeps the run it names, never this one
        if not c.earlier and c.from_run_id is None:
            given["from_run_id"] = str(run_id)
        found.append(given)
    return found


async def prior_confirmations(db, app_state, run: ResearchRun) -> list[dict[str, Any]]:
    """The earlier confirmations on this run's data in its project, given by the same researcher,
    newest first per suggestion; empty on a first run. Each is handed over keyed on this run's
    file: the match on the data is the Platform's (``same_data_as``), so the stage's check of the
    file's sha256 holds for an answer given on the same data saved again."""
    if run.dataset_version_id is None:
        return []
    version = await db.get(DatasetVersion, run.dataset_version_id)
    earlier = await db.scalars(
        select(ResearchRun.id)
        .join(DatasetVersion, DatasetVersion.id == ResearchRun.dataset_version_id)
        .where(
            ResearchRun.id != run.id,
            ResearchRun.project_id == run.project_id,
            ResearchRun.created_by_user_id == run.created_by_user_id,
            same_data_as(version.sha256, version.content_sha256),
        )
        .order_by(ResearchRun.created_at.desc(), ResearchRun.id)
    )
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for run_id in earlier.all():
        for given in await _confirmations(db, app_state, run_id):
            found.setdefault((given["kind"], given["column"]), {**given, "sha256": version.sha256})
    return list(found.values())
