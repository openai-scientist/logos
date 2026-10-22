"""Opaque keyset cursors for the admin audit log.

A cursor names one audit row by ``(created_at, id)`` and is bound to the filter set it
was issued for, so it cannot be replayed against a different query.
"""

import base64
import binascii
import hashlib
import json
from datetime import UTC, datetime
from uuid import UUID

from management.core.errors import APIError

MAX_CURSOR_LENGTH = 256


def _invalid() -> APIError:
    return APIError(422, "INVALID_AUDIT_CURSOR", "Audit cursor is invalid for this query")


def filter_hash(filters: dict[str, object]) -> str:
    canonical = json.dumps(
        {key: None if value is None else str(value) for key, value in filters.items()},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; stored values are always UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def encode(created_at: datetime, event_id: UUID, filters: dict[str, object]) -> str:
    payload = {"t": as_utc(created_at).isoformat(), "i": str(event_id), "f": filter_hash(filters)}
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(raw: str, filters: dict[str, object]) -> tuple[datetime, UUID]:
    if not raw or len(raw) > MAX_CURSOR_LENGTH:
        raise _invalid()
    try:
        data = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        created_at = datetime.fromisoformat(data["t"])
        event_id = UUID(data["i"])
        fingerprint = data["f"]
    except (binascii.Error, ValueError, KeyError, TypeError):
        raise _invalid() from None
    if created_at.utcoffset() is None or fingerprint != filter_hash(filters):
        raise _invalid()
    return created_at.astimezone(UTC), event_id
