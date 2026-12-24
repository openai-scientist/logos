from sqlalchemy import select

from management.audit.models import AuditEvent
from tests.helpers.harness import Harness


async def audit_events(harness: Harness, action: str) -> list[AuditEvent]:
    async with harness.factory() as db:
        return list(await db.scalars(select(AuditEvent).where(AuditEvent.action == action)))
