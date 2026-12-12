"""A Workspace's lease of the model gateway: what it hands a caller instead of the model's key.

The gateway checks on every call that the Workspace is still there and that the data it pins
may still be used, then calls the Workspace's own model. The tokens are counted on the lease.
"""

import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.infra.model_leases import gateway_base, revoke_lease, token_hash
from management.research.models import ModelLease
from management.workspace.models import Workspace

ROLE = "explore"


def gateway_url(settings) -> str:
    """The OpenAI-compatible base URL a Workspace's lease is used at."""
    return f"{gateway_base(settings)}/{ROLE}"


async def lease_for_workspace(db: AsyncSession, settings, workspace: Workspace) -> str:
    """A fresh lease token for ``workspace``, used at ``gateway_url``."""
    token = secrets.token_urlsafe(32)
    db.add(
        ModelLease(
            token_sha256=token_hash(token),
            workspace_id=workspace.id,
            project_id=workspace.project_id,
            role=ROLE,
            expires_at=datetime.now(UTC)
            + timedelta(seconds=settings.model_gateway_lease_ttl_seconds),
        )
    )
    await db.flush()
    return token


async def revoke(db: AsyncSession, token: str, reason: str) -> None:
    await revoke_lease(db, token, reason)


async def workspace_usage(db: AsyncSession, workspace_id: UUID) -> dict[str, int]:
    """The calls and tokens of every lease ``workspace_id`` held."""
    calls, input_tokens, output_tokens = (
        await db.execute(
            select(
                func.coalesce(func.sum(ModelLease.calls), 0),
                func.coalesce(func.sum(ModelLease.input_tokens), 0),
                func.coalesce(func.sum(ModelLease.output_tokens), 0),
            ).where(ModelLease.workspace_id == workspace_id)
        )
    ).one()
    return {
        "calls": int(calls),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
    }
