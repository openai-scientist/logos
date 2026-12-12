"""What every holder of a model lease shares: the gateway's URL, a token's hash and its revoking.

A research run's engines, the PI and a Workspace all lease the model gateway; each feature makes
its own leases, and this module is what they have in common.
"""

import hashlib
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.research.models import ModelLease

GATEWAY_PATH = "/model-gateway"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def gateway_base(settings) -> str:
    base = (settings.engine_callback_base_url or settings.public_base_url).rstrip("/")
    return f"{base}{settings.api_prefix}{GATEWAY_PATH}"


async def revoke_lease(db: AsyncSession, token: str, reason: str) -> None:
    lease = await db.scalar(select(ModelLease).where(ModelLease.token_sha256 == token_hash(token)))
    if lease is not None and lease.revoked_at is None:
        lease.revoked_at, lease.revoked_reason = datetime.now(UTC), reason
