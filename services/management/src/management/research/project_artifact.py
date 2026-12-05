"""The project views as a frozen input artifact of a stage run.

At the start of a stage run the Platform builds the views from the project record and stores them
as a file with its sha256, so a replay of the stage reads the same copy. A failure to build them
never fails the run: the stage gets an empty copy that says why."""

import logging
from uuid import uuid4

from logos_contract import Inputs
from logos_contract.artifacts import PROJECT_VIEWS, ProjectViews
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.infra.file_store import put_json
from management.research.case import load
from management.research.models import ProjectRecord, ResearchRun, RunArtifact, StageRun
from management.research.partitions import partition_views
from management.research.platform_settings import load_platform_settings
from management.research.project_record import (
    backfill_project,
    earlier_tries,
    snapshot_of,
)
from management.research.project_views import build_views, earlier_entries

logger = logging.getLogger(__name__)

FILENAME = "project_views.json"


async def _assemble(
    db, run: ResearchRun, records, own: set[str], scope: str | None, partitions: list
) -> ProjectViews:
    settings = await load_platform_settings(db)
    problem = load(run).problem
    files = {
        str(run_id): sha
        for run_id, sha in await db.execute(
            select(ResearchRun.id, DatasetVersion.sha256)
            .join(DatasetVersion, DatasetVersion.id == ResearchRun.dataset_version_id)
            .where(ResearchRun.project_id == run.project_id)
        )
    }
    views = build_views(
        records,
        run_id=str(run.id),
        run_files=files,
        viewer_snapshot=snapshot_of(run),
        problem=problem.text if problem is not None else None,
        tokens_used=run.tokens_used,
        token_budget=run.token_budget,
        brief_chars=settings.project_brief_chars,
        lesson_min_runs=settings.project_lesson_min_runs,
        owner=str(run.created_by_user_id),
        own_stage_runs=own,
        scope=scope,
    )
    return views.model_copy(update={"partitions": partitions})


async def live_project_views(db, run: ResearchRun, scope: str) -> ProjectViews:
    """The views of the run's project as its records stand now, every scope's work in them, for a
    stage that reads while it runs. It changes nothing. It shows what ``record_view`` shows and no
    more: no estimate, interval or p value, and a verdict word only for another snapshot."""
    records = (
        await db.scalars(select(ProjectRecord).where(ProjectRecord.project_id == run.project_id))
    ).all()
    ledger = await partition_views(db, run, snapshot_of(run))
    return await _assemble(db, run, records, set(), scope, ledger)


def read_in_run(records, run_id, own: set[str]):
    """The records a stage run reads. A run whose project holds no record of another run reads its
    own work from the hand-off objects; only the tests it has already tried count, since a later
    stage of the run reads them as tried on the same rows, the researcher's answers, what its own
    earlier stage runs settled, since a stage run that starts again has lost them, and the
    requests a stage raised, which no hand-off object carries."""
    if not all(r.run_id == run_id for r in records):
        return records
    return [
        r
        for r in records
        if r.kind in ("test", "answer", "request")
        or (r.kind == "premise" and str(r.stage_run_id) in own)
    ]


async def build_project_views(
    db, app_state, run: ResearchRun, stage_key: str | None = None
) -> ProjectViews | None:
    """The views of the run's project; None when no other run of the project left a record. A
    stage run that starts again in the run also takes what the researcher settled in the earlier
    runs of ``stage_key`` in it that ended (superseded, failed or stopped), as it has lost them.
    A failure gives empty views with a gap."""
    try:
        async with db.begin_nested():
            await backfill_project(db, app_state, run.project_id)
        records = (
            await db.scalars(
                select(ProjectRecord).where(ProjectRecord.project_id == run.project_id)
            )
        ).all()
        own: set[str] = set()
        if stage_key is not None:
            own = {
                str(i)
                for i in await db.scalars(
                    select(StageRun.id).where(
                        StageRun.research_run_id == run.id,
                        StageRun.stage_key == stage_key,
                        StageRun.status.in_(("SUPERSEDED", "FAILED", "STOPPED")),
                    )
                )
            }
        records = read_in_run(records, run.id, own)
        ledger = await partition_views(db, run, snapshot_of(run))
        earlier = (
            earlier_entries(await earlier_tries(db, app_state, run, stage_key))
            if stage_key is not None
            else []
        )
        if not records and not ledger and not earlier:
            return None
        views = await _assemble(db, run, records, own, stage_key, ledger)
        return views.model_copy(update={"earlier_entries": earlier})
    except Exception as exc:
        logger.exception("project views of run %s could not be built", run.id)
        return ProjectViews(
            run_id=str(run.id),
            gaps=[f"the project views could not be built ({type(exc).__name__}); none are shown"],
        )


async def store_project_views(
    db, app_state, run: ResearchRun, stage_row: StageRun, views: ProjectViews
) -> RunArtifact:
    """Store the views as an artifact of the stage run."""
    key = f"runs/{run.id}/stages/{stage_row.id}/{uuid4().hex}/{FILENAME}"
    stored = await put_json(app_state.file_store, key, views.model_dump(mode="json", by_alias=True))
    artifact = RunArtifact(
        run_id=run.id,
        stage_run_id=stage_row.id,
        kind="other",
        schema_id=PROJECT_VIEWS,
        version=1,
        is_primary=False,
        filename=FILENAME,
        content_type="application/json",
        storage_key=key,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
    )
    db.add(artifact)
    await db.flush()
    return artifact


def without_views(inputs: Inputs) -> Inputs:
    """The inputs minus any views a send-back or rerun carried over from an earlier stage run."""
    kept = [a for a in inputs.artifacts if a.schema_id != PROJECT_VIEWS]
    return inputs.model_copy(update={"artifacts": kept})
