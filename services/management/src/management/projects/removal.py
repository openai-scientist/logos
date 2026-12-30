"""Removes a project and everything recorded under it.

Most tables point at projects with ON DELETE RESTRICT, so rows go child first. The audit
log has no foreign key to projects: it keeps which actions happened, and loses their details,
which can hold project, dataset and file names, except for releases: who was given which
package, and which file left, stays provable. The cost ledger stays too: it is a financial
record, purged only by age (`research.ledger_retention`). So do the governance records of what
data left and under which decision: release manifests, share grants (revoked here, so nothing
more is served), data-use grants and dataset classifications. None of them has a foreign key to
the project.
"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.models import AuditEvent
from management.configuration.models import ConfigVersion
from management.connections.models import DataConnection, GoogleConnectionGrant
from management.datasets.models import (
    Dataset,
    DatasetVersion,
)
from management.papers.models import PaperEvidence, PaperIndex
from management.projects.models import (
    Notification,
    NotificationPreference,
    Project,
    ProjectFile,
    ProjectMembership,
    ReportApproval,
    ReportComment,
    SpendingAlert,
    TokenRequestRecord,
)
from management.research.release.models import ShareGrant
from management.workspace.models import StudyRecord, Workspace


async def delete_project_rows(db: AsyncSession, project_id: UUID) -> list[str]:
    """Delete the project's rows; return the stored-file keys to remove once committed."""
    datasets = select(Dataset.id).where(Dataset.project_id == project_id)

    workspaces = [
        str(w)
        for w in await db.scalars(select(Workspace.id).where(Workspace.project_id == project_id))
    ]

    keys: list[str] = []
    for column, where in (
        (ProjectFile.storage_key, ProjectFile.project_id == project_id),
        (DatasetVersion.storage_key, DatasetVersion.dataset_id.in_(datasets)),
        (StudyRecord.payload[("data", "table", "storage_key")].as_string(),
         (StudyRecord.study_id == project_id) & (StudyRecord.object_kind == "execution.package")),
    ):  # fmt: skip
        keys.extend(key for key in await db.scalars(select(column).where(where)) if key)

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
    for statement in (
        delete(Notification).where(Notification.project_id == project_id),
        delete(ReportComment).where(ReportComment.project_id == project_id),
        delete(ReportApproval).where(ReportApproval.project_id == project_id),
        delete(TokenRequestRecord).where(TokenRequestRecord.project_id == project_id),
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
