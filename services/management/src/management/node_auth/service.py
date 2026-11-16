"""Sign-in for the Local Node desktop app: OAuth 2.0 authorization code with PKCE (S256), a
system browser and a loopback redirect (RFC 8252), with short-lived access tokens and rotating
refresh tokens bound to one device (RFC 9700).

Signing in identifies the researcher and registers the device's key. It grants nothing else:
the device reaches a project only through a connection (a runner) the researcher makes, and a
Researcher's connection waits for the Project Manager.
"""

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.security import token_digest
from management.node_auth.models import NodeAuthCode, NodeDevice, NodeToken
from management.runners.models import Runner

CLIENT_ID = "logos-local-node"
CODE_TTL = timedelta(minutes=2)
ACCESS_TTL = timedelta(hours=1)
REFRESH_TTL = timedelta(days=30)
ACCESS_PREFIX = "lna_"
REFRESH_PREFIX = "lnr_"
# Only the IPv4 loopback with an explicit port and a fixed path (RFC 8252 section 7.3).
REDIRECT_URI = re.compile(r"^http://127\.0\.0\.1:(\d{4,5})/callback$")
BASE64URL = re.compile(r"^[A-Za-z0-9_-]+$")


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def invalid_grant() -> APIError:
    return APIError(
        400,
        "INVALID_GRANT",
        "The sign-in could not be completed. Start Sign in with Logos again from the Local Node.",
    )


def validate_authorize(redirect_uri: str, challenge: str, method: str, state: str) -> None:
    match = REDIRECT_URI.match(redirect_uri)
    if match is None or not 1024 <= int(match.group(1)) <= 65535:
        raise APIError(400, "REDIRECT_URI_INVALID", "Only the Local Node's loopback address works")
    if method != "S256" or len(challenge) != 43 or not BASE64URL.match(challenge):
        raise APIError(400, "PKCE_REQUIRED", "A PKCE S256 code challenge is required")
    if not 16 <= len(state) <= 128 or not BASE64URL.match(state):
        raise APIError(400, "STATE_INVALID", "The sign-in request has no valid state")


def create_code(
    db: AsyncSession, user_id: UUID, challenge: str, redirect_uri: str, device_name: str
) -> str:
    code = secrets.token_urlsafe(32)
    db.add(
        NodeAuthCode(
            code_digest=token_digest(code),
            user_id=user_id,
            code_challenge=challenge,
            redirect_uri=redirect_uri,
            device_name=device_name,
            expires_at=datetime.now(UTC) + CODE_TTL,
        )
    )
    return code


def pkce_matches(verifier: str, challenge: str) -> bool:
    if not 43 <= len(verifier) <= 128 or not BASE64URL.match(verifier):
        return False
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return hmac.compare_digest(expected, challenge)


async def redeem_code(
    db: AsyncSession, code: str, verifier: str, redirect_uri: str
) -> NodeAuthCode:
    row = await db.scalar(
        select(NodeAuthCode).where(NodeAuthCode.code_digest == token_digest(code)).with_for_update()
    )
    now = datetime.now(UTC)
    if row is None or row.used_at is not None or _aware(row.expires_at) <= now:
        raise invalid_grant()
    # Spent even when the verifier is wrong: a code is tried once.
    row.used_at = now
    if row.redirect_uri != redirect_uri or not pkce_matches(verifier, row.code_challenge):
        await db.commit()  # keep the code spent although the request fails
        raise invalid_grant()
    return row


async def register_device(
    db: AsyncSession,
    user_id: UUID,
    *,
    node_id: str,
    public_key: str,
    name: str,
    node_version: str,
    ledger_hash: str,
    ledger_sequence: int,
) -> NodeDevice:
    """The user's device for this node. Signing in again on the same node reuses it; a new key
    for the same node revokes what the old key could reach."""
    device = await db.scalar(
        select(NodeDevice)
        .where(NodeDevice.user_id == user_id, NodeDevice.node_id == node_id)
        .with_for_update()
    )
    now = datetime.now(UTC)
    if device is None:
        device = NodeDevice(
            user_id=user_id,
            node_id=node_id,
            public_key=public_key,
            name=name,
            node_version=node_version,
            ledger_base_hash=ledger_hash,
            ledger_base_sequence=ledger_sequence,
            last_seen_at=now,
        )
        db.add(device)
        await db.flush()
        return device
    if device.public_key != public_key:
        await db.execute(
            update(Runner)
            .where(Runner.device_id == device.id, Runner.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        device.public_key = public_key
        device.ledger_base_hash, device.ledger_base_sequence = ledger_hash, ledger_sequence
    device.name, device.node_version = name, node_version
    device.revoked_at = None
    device.last_seen_at = now
    return device


@dataclass(frozen=True, slots=True)
class IssuedTokens:
    access_token: str
    refresh_token: str
    expires_in: int


def issue_tokens(db: AsyncSession, device_id: UUID, family_id: UUID | None = None) -> IssuedTokens:
    now = datetime.now(UTC)
    family = family_id or uuid4()
    access = ACCESS_PREFIX + secrets.token_urlsafe(32)
    refresh = REFRESH_PREFIX + secrets.token_urlsafe(48)
    db.add_all(
        [
            NodeToken(
                device_id=device_id,
                family_id=family,
                kind="access",
                token_digest=token_digest(access),
                expires_at=now + ACCESS_TTL,
            ),
            NodeToken(
                device_id=device_id,
                family_id=family,
                kind="refresh",
                token_digest=token_digest(refresh),
                expires_at=now + REFRESH_TTL,
            ),
        ]
    )
    return IssuedTokens(access, refresh, int(ACCESS_TTL.total_seconds()))


async def revoke_family(db: AsyncSession, family_id: UUID) -> None:
    await db.execute(
        update(NodeToken)
        .where(NodeToken.family_id == family_id, NodeToken.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )


async def revoke_device_tokens(db: AsyncSession, device_id: UUID) -> None:
    await db.execute(
        update(NodeToken)
        .where(NodeToken.device_id == device_id, NodeToken.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )


async def refresh(db: AsyncSession, refresh_token: str) -> tuple[NodeDevice, IssuedTokens]:
    """Rotate: the refresh token works once. A second use means it leaked, so the whole family
    stops working and the device must sign in again."""
    if not refresh_token.startswith(REFRESH_PREFIX):
        raise invalid_grant()
    row = await db.scalar(
        select(NodeToken)
        .where(NodeToken.token_digest == token_digest(refresh_token), NodeToken.kind == "refresh")
        .with_for_update()
    )
    now = datetime.now(UTC)
    if row is None:
        raise invalid_grant()
    if row.used_at is not None:
        await revoke_family(db, row.family_id)
        await db.commit()
        raise invalid_grant()
    device = await db.get(NodeDevice, row.device_id)
    if (
        row.revoked_at is not None
        or _aware(row.expires_at) <= now
        or device is None
        or device.revoked_at is not None
    ):
        raise invalid_grant()
    row.used_at = now
    # The old access token of the family ends with the rotation.
    await db.execute(
        update(NodeToken)
        .where(
            NodeToken.family_id == row.family_id,
            NodeToken.kind == "access",
            NodeToken.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    return device, issue_tokens(db, device.id, row.family_id)


async def device_for_access_token(db: AsyncSession, token: str) -> NodeDevice | None:
    """The device of a valid access token. Raises for an expired token or a revoked device so the
    Node can tell refreshing from signing in again; None when it is not an access token at all."""
    if not token.startswith(ACCESS_PREFIX):
        return None
    row = await db.scalar(
        select(NodeToken).where(
            NodeToken.token_digest == token_digest(token), NodeToken.kind == "access"
        )
    )
    if row is None:
        raise APIError(401, "TOKEN_INVALID", "Sign in to the Local Node again")
    device = await db.get(NodeDevice, row.device_id)
    if device is None or device.revoked_at is not None:
        raise APIError(401, "DEVICE_REVOKED", "This device was removed from the account")
    if row.revoked_at is not None:
        raise APIError(401, "TOKEN_INVALID", "Sign in to the Local Node again")
    if _aware(row.expires_at) <= datetime.now(UTC):
        raise APIError(401, "TOKEN_EXPIRED", "The access token expired; refresh it")
    return device


async def connected_runners(
    db: AsyncSession, device_id: UUID, *, approved_only: bool = True
) -> list[Runner]:
    query = select(Runner).where(Runner.device_id == device_id, Runner.revoked_at.is_(None))
    if approved_only:
        query = query.where(Runner.approval == "approved")
    return list(await db.scalars(query))
