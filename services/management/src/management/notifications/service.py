from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.run_scope import READING_STATES
from management.core.roles import ProjectRole
from management.identity.models import User, UserStatus
from management.notifications.notification_stream import notifications_changed
from management.notifications.preferences import (
    MANDATORY_KINDS,
    emails_kind,
    muted_users,
    project_email_groups,
)
from management.projects.models import (
    Notification,
    NotificationEmail,
    NotificationPreference,
    ProjectMembership,
)
from management.research.models import WORKSPACE_PACKAGE_ORIGIN, ReviewAssignment, RunArtifact


def notify_user(
    db: AsyncSession,
    recipient_user_id: UUID,
    kind: str,
    *,
    project_id: UUID,
    run_id: UUID | None = None,
    actor_user_id: UUID | None = None,
) -> None:
    """Send a notice about the user's own access, which preferences cannot turn off.

    Every other kind goes through ``notify_project_members``, which honours them.
    """
    if kind not in MANDATORY_KINDS:
        raise ValueError(f"{kind} notices follow preferences; use notify_project_members")
    _add(
        db,
        recipient_user_id,
        kind,
        project_id=project_id,
        run_id=run_id,
        actor_user_id=actor_user_id,
    )


def _add(
    db: AsyncSession,
    recipient_user_id: UUID,
    kind: str,
    *,
    project_id: UUID,
    run_id: UUID | None,
    actor_user_id: UUID | None,
    dataset_id: UUID | None = None,
    note: str | None = None,
    workspace_id: UUID | None = None,
    subject_id: str | None = None,
) -> None:
    db.add(
        Notification(
            recipient_user_id=recipient_user_id,
            kind=kind,
            project_id=project_id,
            run_id=run_id,
            actor_user_id=actor_user_id,
            dataset_id=dataset_id,
            note=note,
            workspace_id=workspace_id,
            subject_id=subject_id,
        )
    )
    notifications_changed(db, recipient_user_id)


async def drop_invitation_notices(
    db: AsyncSession, user_id: UUID, project_id: UUID, *, joined: bool = False
) -> None:
    """Remove the user's invitation notices for a project.

    Called when the invitation is answered, cancelled or sent again, so an old notice
    never comes back with a later invitation to the same project. Someone who joins
    again also loses the notice that they were once removed.
    """
    kinds = ["project_invited", "removed_from_project"] if joined else ["project_invited"]
    await db.execute(
        delete(Notification).where(
            Notification.recipient_user_id == user_id,
            Notification.project_id == project_id,
            Notification.kind.in_(kinds),
        )
    )
    notifications_changed(db, user_id)


# One event can reach the same notice from two places in one transaction (a stop opening
# also moves the run to awaiting review). A run notice the recipient already has, unread
# and this recent, is not sent again.
DUPLICATE_WINDOW = timedelta(seconds=10)


async def _writing_workspace(db: AsyncSession, run_id: UUID) -> UUID | None:
    """The Writing Workspace that started the run, when one did: its inputs name it."""
    named = await db.scalar(
        select(RunArtifact.artifact_metadata["workspace_id"].as_string())
        .where(
            RunArtifact.run_id == run_id,
            RunArtifact.artifact_metadata["origin"].as_string() == WORKSPACE_PACKAGE_ORIGIN,
        )
        .limit(1)
    )
    try:
        return UUID(str(named)) if named else None
    except ValueError:
        return None


async def notify_project_members(
    db: AsyncSession,
    project_id: UUID,
    kind: str,
    *,
    run_id: UUID | None = None,
    actor_user_id: UUID | None = None,
    roles: Iterable[ProjectRole] | None = None,
    exclude_user_id: UUID | None = None,
    only_user_id: UUID | None = None,
    dataset_id: UUID | None = None,
    note: str | None = None,
    workspace_id: UUID | None = None,
    subject_id: str | None = None,
) -> None:
    """Notify the project's active members, in the caller's transaction.

    ``workspace_id`` and ``subject_id`` name what a Workspace notice is about (a link between
    Workspaces: the source Workspace and the link's id), so the client opens it.

    A dataset notice (``dataset_id``) is in-app only: it has no email.

    People removed from the project and suspended users get nothing, also when
    ``only_user_id`` names them. Members who turned this kind of notice off get no in-app
    notice. While a Project Manager has email on for the kind's group, every recipient also
    gets it by email, queued here and sent after commit.
    """
    query = (
        select(ProjectMembership.user_id)
        .join(User, User.id == ProjectMembership.user_id)
        .where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.status == "active",
            User.status == UserStatus.ACTIVE,
        )
    )
    if roles is not None:
        query = query.where(ProjectMembership.role_code.in_(list(roles)))
    if run_id is not None:
        # A Reviewer hears of a run only when they were asked to review it.
        assigned = select(ReviewAssignment.id).where(
            ReviewAssignment.run_id == run_id,
            ReviewAssignment.reviewer_user_id == ProjectMembership.user_id,
            ReviewAssignment.state.in_(READING_STATES),
        )
        query = query.where(
            or_(ProjectMembership.role_code != ProjectRole.REVIEWER, assigned.exists())
        )
    if exclude_user_id is not None:
        query = query.where(ProjectMembership.user_id != exclude_user_id)
    if only_user_id is not None:
        query = query.where(ProjectMembership.user_id == only_user_id)
    recipients = list((await db.scalars(query)).all())
    if run_id is not None and workspace_id is None:
        # a run a Writing Workspace started is that Workspace's writing: its notices open it
        workspace_id = await _writing_workspace(db, run_id)
    if recipients and run_id is not None:
        already = set(
            (
                await db.scalars(
                    select(Notification.recipient_user_id).where(
                        Notification.recipient_user_id.in_(recipients),
                        Notification.kind == kind,
                        Notification.run_id == run_id,
                        Notification.read_at.is_(None),
                        Notification.created_at >= datetime.now(UTC) - DUPLICATE_WINDOW,
                    )
                )
            ).all()
        )
        # Notices this transaction added and has not flushed yet are not in the query's reach.
        already |= {
            obj.recipient_user_id
            for obj in db.new
            if isinstance(obj, Notification)
            and obj.kind == kind
            and obj.run_id == run_id
            and obj.read_at is None
        }
        recipients = [user_id for user_id in recipients if user_id not in already]
    if not recipients:
        return
    muted = await muted_users(db, project_id, kind, recipients)
    email = emails_kind(await project_email_groups(db, project_id), kind)
    for user_id in recipients:
        if user_id not in muted:
            _add(
                db,
                user_id,
                kind,
                project_id=project_id,
                run_id=run_id,
                actor_user_id=actor_user_id,
                dataset_id=dataset_id,
                note=note,
                workspace_id=workspace_id,
                subject_id=subject_id,
            )
        if email and dataset_id is None:
            db.add(
                NotificationEmail(
                    recipient_user_id=user_id,
                    kind=kind,
                    project_id=project_id,
                    run_id=run_id,
                    actor_user_id=actor_user_id,
                )
            )


async def drop_preferences(db: AsyncSession, project_id: UUID, user_id: UUID) -> None:
    """Forget a member's notice choices when they leave; joining again starts from defaults."""
    await db.execute(
        delete(NotificationPreference).where(
            NotificationPreference.project_id == project_id,
            NotificationPreference.user_id == user_id,
        )
    )
