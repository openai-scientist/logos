"""Removes a project and everything recorded under it.

Most tables point at projects with ON DELETE RESTRICT, so rows go child first. The audit
log has no foreign key to projects: it keeps which actions happened, and loses their details,
which can hold project, dataset and file names, except for releases: who was given which
package, and which file left, stays provable. The cost ledger stays too: it is a financial
record, purged only by age (`research.ledger_retention`). So do the governance records of what
data left and under which decision: release manifests, share grants (revoked here, so nothing
more is served), data-use grants and dataset classifications. None of them has a foreign key to
the project. The engines and the AI PI keep their
own copy of each run; the stage runs and consultations of the project go to ``pending_purges`` in
the same transaction, and the sweep makes those services delete them.
"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.models import AuditEvent
from management.configuration.models import ConfigSnapshot, ConfigVersion
from management.connections.models import DataConnection, GoogleConnectionGrant
from management.datasets.models import (
    Dataset,
    DatasetVersion,
)
from management.papers.models import PaperEvidence, PaperIndex
from management.projects.models import (
    Comment,
    Notification,
    NotificationPreference,
    Project,
    ProjectFile,
    ProjectMembership,
    SpendingAlert,
)
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import (
    OVERSIGHT_TARGET,
    ConflictDeclaration,
    PendingPurge,
    PiConsultation,
    PiNote,
    ProjectRecord,
    ResearchContext,
    ResearchRun,
    ReviewAssignment,
    RunArtifact,
    RunEvent,
    RunGate,
    StageDecision,
    StageRun,
    WritingDocumentVersion,
)
from management.research.release.models import ShareGrant
from management.workspace.models import Workspace


async def delete_project_rows(db: AsyncSession, project_id: UUID) -> list[str]:
    """Delete the project's rows; return the stored-file keys to remove once committed."""
    runs = select(ResearchRun.id).where(ResearchRun.project_id == project_id)
    stages = select(StageRun.id).where(StageRun.research_run_id.in_(runs))
    datasets = select(Dataset.id).where(Dataset.project_id == project_id)

    workspaces = [
        str(w)
        for w in await db.scalars(select(Workspace.id).where(Workspace.project_id == project_id))
    ]

    keys: list[str] = []
    for column, where in (
        (ProjectFile.storage_key, ProjectFile.project_id == project_id),
        (DatasetVersion.storage_key, DatasetVersion.dataset_id.in_(datasets)),
        (RunArtifact.storage_key, RunArtifact.run_id.in_(runs)),
    ):
        keys.extend(key for key in await db.scalars(select(column).where(where)) if key)

    held = set(await db.execute(select(PendingPurge.engine_key, PendingPurge.engine_run_id)))
    stored_runs = await db.execute(
        select(StageRun.engine_key, StageRun.engine_run_id).where(
            StageRun.id.in_(stages), StageRun.engine_run_id.is_not(None)
        )
    )
    consultations = await db.scalars(
        select(PiConsultation.id).where(PiConsultation.research_run_id.in_(runs))
    )
    targets = [(key, run_id) for key, run_id in stored_runs]
    targets += [(OVERSIGHT_TARGET, str(consultation_id)) for consultation_id in consultations]
    for target in dict.fromkeys(targets):
        if target not in held:
            db.add(PendingPurge(engine_key=target[0], engine_run_id=target[1]))

    await db.execute(
        update(AuditEvent)
        .where(AuditEvent.project_id == project_id, AuditEvent.action.not_like("release.%"))
        .values(details={})
    )
    await db.execute(
        update(ShareGrant)
        .where(ShareGrant.project_id == project_id, ShareGrant.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )

    # The Study Record is only added to; the project's records go with it, by cascade.
    postgres = db.bind.dialect.name == "postgresql"
    if postgres:
        await db.execute(text("SET LOCAL logos.study_removal = 'on'"))
    # Stage runs and decisions point at each other; break those links first.
    await db.execute(
        update(StageRun)
        .where(StageRun.id.in_(stages))
        .values(prior_stage_run_id=None, origin_decision_id=None)
    )
    for statement in (
        delete(ProjectRecord).where(ProjectRecord.project_id == project_id),
        delete(Comment).where(Comment.run_id.in_(runs)),
        delete(PiNote).where(PiNote.research_run_id.in_(runs)),
        delete(PiConsultation).where(PiConsultation.research_run_id.in_(runs)),
        delete(StageDecision).where(StageDecision.stage_run_id.in_(stages)),
        delete(RunArtifact).where(RunArtifact.run_id.in_(runs)),
        delete(WritingDocumentVersion).where(WritingDocumentVersion.run_id.in_(runs)),
        delete(RunEvent).where(RunEvent.run_id.in_(runs)),
        delete(RunGate).where(RunGate.run_id.in_(runs)),
        delete(RunnerJob).where(RunnerJob.stage_run_id.in_(stages)),
        delete(StageRun).where(StageRun.id.in_(stages)),
        delete(Notification).where(
            (Notification.project_id == project_id) | Notification.run_id.in_(runs)
        ),
        delete(ResearchSeal).where(ResearchSeal.research_run_id.in_(runs)),
        delete(ReviewAssignment).where(ReviewAssignment.run_id.in_(runs)),
        delete(ConflictDeclaration).where(ConflictDeclaration.run_id.in_(runs)),
        delete(ResearchRun).where(ResearchRun.project_id == project_id),
        delete(ResearchContext).where(ResearchContext.project_id == project_id),
        delete(DatasetVersion).where(DatasetVersion.dataset_id.in_(datasets)),
        delete(Dataset).where(Dataset.project_id == project_id),
        delete(DataConnection).where(DataConnection.project_id == project_id),
        delete(GoogleConnectionGrant).where(GoogleConnectionGrant.project_id == project_id),
        delete(PaperEvidence).where(PaperEvidence.project_id == project_id),
        delete(PaperIndex).where(PaperIndex.project_id == project_id),
        delete(ProjectFile).where(ProjectFile.project_id == project_id),
        delete(ConfigVersion).where(
            ConfigVersion.scope_type == "project", ConfigVersion.scope_id == str(project_id)
        ),
        delete(ConfigVersion).where(
            ConfigVersion.scope_type == "workspace", ConfigVersion.scope_id.in_(workspaces)
        ),
        delete(ConfigSnapshot).where(ConfigSnapshot.project_id == project_id),
        delete(NotificationPreference).where(NotificationPreference.project_id == project_id),
        delete(SpendingAlert).where(SpendingAlert.project_id == project_id),
        delete(ProjectMembership).where(ProjectMembership.project_id == project_id),
        delete(Project).where(Project.id == project_id),
    ):
        await db.execute(statement.execution_options(synchronize_session=False))
    if postgres:
        await db.execute(text("SET LOCAL logos.study_removal = 'off'"))
    # Keys may repeat (a review re-read); remove each file once.
    return list(dict.fromkeys(keys))
