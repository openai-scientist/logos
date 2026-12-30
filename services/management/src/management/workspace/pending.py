"""What of a project's stages is open or waits for a decision, read from the Study Record in
whichever Run it was written. Only the models are read here, so that what the project shows of
itself (its status, each member's list of what waits) can ask without importing the stages."""

from collections.abc import Collection
from uuid import UUID

from sqlalchemy import Select, select
from sqlalchemy.orm import aliased

from management.workspace.models import StudyRecord, Workspace

LINK, DESIGN = "link.request", "design.protocol"
#: The Workspaces whose Runs are the project's research; Explore is one member's own reading.
STAGE_KINDS = ("data", "question", "design", "execution")


def _finished(started, status: str | None = None):
    end = aliased(StudyRecord)
    return (
        select(end.id)
        .where(
            end.workspace_id == started.workspace_id,
            end.object_id == started.object_id,
            end.kind == "run.finished",
            *(() if status is None else (end.status == status,)),
        )
        .exists()
    )


def stage_runs(project_ids: Collection[UUID], *, completed: bool = False) -> Select:
    """The start of every Run of a stage that is open (or, asked for, that was completed), each
    with its Workspace."""
    return (
        select(StudyRecord, Workspace)
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(
            StudyRecord.study_id.in_(project_ids),
            StudyRecord.kind == "run.started",
            Workspace.kind.in_(STAGE_KINDS),
            _finished(StudyRecord, "completed") if completed else ~_finished(StudyRecord),
        )
        .order_by(StudyRecord.created_at)
        .execution_options(include_all_runs=True)
    )


def _standing(project_ids: Collection[UUID], object_kind: str, statuses: Collection[str]) -> Select:
    """The step each object of ``object_kind`` stands at, where that is one of ``statuses``. A
    step on an older version (superseded by its lock) is not where the object stands, and a
    stale mark has no status."""
    later = aliased(StudyRecord)
    return (
        select(StudyRecord, Workspace)
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(
            StudyRecord.study_id.in_(project_ids),
            StudyRecord.object_kind == object_kind,
            StudyRecord.status.in_(statuses),
            ~select(later.id)
            .where(
                later.workspace_id == StudyRecord.workspace_id,
                later.object_id == StudyRecord.object_id,
                later.object_kind == object_kind,
                later.status.is_not(None),
                later.version >= StudyRecord.version,
                later.seq > StudyRecord.seq,
            )
            .exists(),
        )
        .order_by(StudyRecord.created_at)
        .execution_options(include_all_runs=True)
    )


def links(project_ids: Collection[UUID], statuses: Collection[str]) -> Select:
    return _standing(project_ids, LINK, statuses)


def designs(project_ids: Collection[UUID], statuses: Collection[str]) -> Select:
    """Only designs whose Run is open: a finished Run takes no decision."""
    start = aliased(StudyRecord)
    return _standing(project_ids, DESIGN, statuses).where(
        select(start.id)
        .where(
            start.workspace_id == StudyRecord.workspace_id,
            start.object_id == StudyRecord.run_id,
            start.kind == "run.started",
            ~_finished(start),
        )
        .exists()
    )
