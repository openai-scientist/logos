"""`MembershipChanged` for every change of a project membership's status or role.

A flush listener sees the change wherever the code makes it (invite, accept, decline, revoke,
role change, transfer), so no path can forget the event; the event joins the same flush.
"""

from typing import Any
from uuid import uuid4

from sqlalchemy import event, inspect
from sqlalchemy.orm import Session

from management.db.outbox import DomainEvent
from management.projects.models import ProjectMembership


def _changed(membership: ProjectMembership) -> bool:
    state = inspect(membership)
    return any(state.attrs[name].history.has_changes() for name in ("status", "role_code"))


@event.listens_for(Session, "before_flush")
def _membership_changed(session: Session, _context: Any, _instances: Any) -> None:
    changed = [m for m in session.new if isinstance(m, ProjectMembership)]
    changed += [m for m in session.dirty if isinstance(m, ProjectMembership) and _changed(m)]
    for membership in changed:
        if membership.id is None:
            membership.id = uuid4()
        session.add(
            DomainEvent(
                type="MembershipChanged",
                aggregate_type="project_membership",
                aggregate_id=str(membership.id),
                project_id=membership.project_id,
                payload={
                    "user_id": str(membership.user_id),
                    "role": membership.role_code,
                    "status": membership.status,
                },
            )
        )
