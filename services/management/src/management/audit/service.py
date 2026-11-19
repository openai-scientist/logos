from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.chain import queue
from management.audit.models import AuditEvent
from management.audit.secrets import mask_values


def record_audit(
    db: AsyncSession,
    *,
    actor_user_id: UUID | None,
    action: str,
    resource_type: str,
    resource_id: UUID | str,
    request_id: str | None = None,
    project_id: UUID | None = None,
    details: dict[str, Any] | None = None,
    actor_kind: str = "user",
    on_behalf_of_user_id: UUID | None = None,
    outcome: str = "allowed",
    error_code: str | None = None,
    command_id: str | None = None,
    source_event_id: str | None = None,
    policy_version: str | None = None,
) -> None:
    """Add an audit row to the caller's transaction; it is chained when the transaction commits.

    The row is written only if the transaction commits, so audit and the change it records
    are atomic. A secret inside a details string is masked before it is stored.
    """
    created_at = datetime.now(UTC)
    previous = db.info.get("last_audit_timestamp")
    if previous is not None and created_at <= previous:
        created_at = previous + timedelta(microseconds=1)
    db.info["last_audit_timestamp"] = created_at
    queue(
        db.sync_session,
        AuditEvent(
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id),
            request_id=request_id,
            project_id=project_id,
            details=mask_values(details or {}),
            created_at=created_at,
            actor_kind=actor_kind,
            on_behalf_of_user_id=on_behalf_of_user_id,
            outcome=outcome,
            error_code=error_code,
            command_id=command_id,
            source_event_id=source_event_id,
            policy_version=policy_version,
        ),
    )
