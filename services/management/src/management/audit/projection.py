"""Shared audit row projection and the details sanitizer for admin audit routes."""

import re
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.models import AuditEvent
from management.audit.secrets import find_secret, mask_secrets
from management.identity.models import User

# A details key is dropped when any of its ``_``/``-`` separated segments is one of these.
DENIED_KEY_SEGMENTS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "tokens",
        "apikey",
        "key",
        "cookie",
        "csrf",
        "authorization",
        "auth",
        "otp",
        "email",
        "body",
        "prompt",
        "sql",
        "trace",
        "credential",
        "dsn",
    }
)
# Known-harmless keys whose segments would otherwise match the deny-set.
SAFE_KEYS = frozenset(
    {
        "token_budget",
        "previous_token_budget",
        "tokens_used",
        "token_limit",
        "token_ceiling",
        "trace_id",
        "email_verified",
    }
)
MAX_DEPTH = 4
MAX_STRING_LENGTH = 200
MASK = "•••"
_SECRET_VALUE = re.compile(r"^(sk-|bearer |eyj)", re.IGNORECASE)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SEGMENT_SPLIT = re.compile(r"[_\-]")


class AuditItem(BaseModel):
    id: str
    actor_user_id: str | None
    actor_display_name: str | None = Field(
        default=None, description="The actor's display name, or null for system events."
    )
    action: str
    resource_type: str
    resource_id: str
    project_id: str | None
    request_id: str | None
    details: dict
    created_at: datetime


def _denied(key: str) -> bool:
    lowered = _CAMEL_BOUNDARY.sub("_", key).lower()
    if lowered in SAFE_KEYS:
        return False
    return any(segment in DENIED_KEY_SEGMENTS for segment in _SEGMENT_SPLIT.split(lowered))


def _clean(value: object, depth: int) -> object:
    if isinstance(value, dict):
        if depth >= MAX_DEPTH:
            return MASK
        return {
            key: _clean(item, depth + 1) for key, item in value.items() if not _denied(str(key))
        }
    if isinstance(value, list):
        if depth >= MAX_DEPTH:
            return MASK
        return [_clean(item, depth + 1) for item in value]
    if isinstance(value, str):
        if _SECRET_VALUE.match(value):
            return MASK
        if find_secret(value):
            value = mask_secrets(value)
        return value[:MAX_STRING_LENGTH]
    return value


def sanitize_details(details: dict | None) -> dict:
    cleaned = _clean(details or {}, 0)
    return cleaned if isinstance(cleaned, dict) else {}


async def audit_items(db: AsyncSession, rows: Sequence[AuditEvent]) -> list[AuditItem]:
    """Project rows with actor display names; ``details`` are sanitized: no secret leaves."""
    actor_ids = {row.actor_user_id for row in rows if row.actor_user_id}
    names: dict = {}
    if actor_ids:
        name_rows = await db.execute(
            select(User.id, User.display_name).where(User.id.in_(actor_ids))
        )
        names = {user_id: name for user_id, name in name_rows.all()}
    return [
        AuditItem(
            id=str(row.id),
            actor_user_id=str(row.actor_user_id) if row.actor_user_id else None,
            actor_display_name=names.get(row.actor_user_id),
            action=row.action,
            resource_type=row.resource_type,
            resource_id=row.resource_id,
            project_id=str(row.project_id) if row.project_id else None,
            request_id=row.request_id,
            details=sanitize_details(row.details),
            created_at=row.created_at,
        )
        for row in rows
    ]
