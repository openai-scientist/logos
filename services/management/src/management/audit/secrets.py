"""Find provider keys and other secrets in text people send and in what audit hands out.

A value that looks like a key is refused at the door and never stored; an operator is told
through one open incident per route. The routes that exist to take a key (model credentials,
data connections, engine settings, sign-in and the engine and runner callbacks) are exempt.
"""

import json
import re
from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from management.audit.models import Incident
from management.core.errors import APIError

MASK = "•••"
_START = r"(?<![A-Za-z0-9])"  # not in the middle of a longer word
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "provider_key": re.compile(_START + r"sk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_\-]{20,}"),
    "aws_access_key": re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"),
    "github_token": re.compile(_START + r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{30,}"),
    "slack_token": re.compile(_START + r"xox[abprs]-[A-Za-z0-9\-]{10,}"),
    "google_api_key": re.compile(_START + r"AIza[0-9A-Za-z_\-]{35}"),
    "jwt": re.compile(_START + r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]+"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{20,}=*"),
}
EXEMPT_PATHS = re.compile(
    r"/(?:internal|auth|model-gateway)/|/admin/models(?:/|$)|/admin/engines/[^/]+/settings|/connections(?:/|$)"
)
SCANNED_METHODS = frozenset({"POST", "PUT", "PATCH"})


def find_secret(text: str) -> str | None:
    """The name of the first secret pattern the text matches, or None."""
    for name, pattern in SECRET_PATTERNS.items():
        if pattern.search(text):
            return name
    return None


def mask_secrets(text: str) -> str:
    for pattern in SECRET_PATTERNS.values():
        text = pattern.sub(MASK, text)
    return text


def mask_values(value: object) -> object:
    """A copy of a JSON value with every secret inside its strings masked; keys are kept."""
    if isinstance(value, dict):
        return {key: mask_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_values(item) for item in value]
    if isinstance(value, str):
        return mask_secrets(value)
    return value


def _strings(value: object, where: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{where}[{index}]")
    elif isinstance(value, str):
        yield where, value


def find_secret_in(value: object) -> tuple[str, str] | None:
    """The field path and pattern name of the first secret in a JSON value, or None."""
    for where, text in _strings(value, ""):
        name = find_secret(text)
        if name:
            return where, name
    return None


async def refuse_secrets(request: Request) -> None:
    """Refuse a JSON body, or the text fields of a form, that carry a secret before any route
    stores it. Uploaded files are data, not fields, and are not scanned here."""
    if request.method not in SCANNED_METHODS or EXEMPT_PATHS.search(request.url.path):
        return
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type or "x-www-form-urlencoded" in content_type:
        form = await request.form()  # parsed once: the route reads the same parsed form
        body = {key: value for key, value in form.multi_items() if isinstance(value, str)}
    elif "json" in content_type:
        raw = await request.body()
        if not raw:
            return
        try:
            body = json.loads(raw)
        except ValueError:
            return  # the route's own validation answers
    else:
        return
    found = find_secret_in(body)
    if found is None:
        return
    field, pattern = found
    route = getattr(request.scope.get("route"), "path", None) or request.url.path
    await _open_incident(request, route=route, field=field, pattern=pattern)
    raise APIError(
        422,
        "VALIDATION_FAILED",
        f"The field '{field}' looks like a secret ({pattern}); remove it and send again",
        reason="M12.SECRET_DETECTED",
    )


async def _open_incident(request: Request, *, route: str, field: str, pattern: str) -> None:
    """One open incident per route, in its own transaction: the request itself fails."""
    subject = f"route:{request.method} {route}"[:120]
    async with request.app.state.session_factory() as db:
        exists = await db.scalar(
            select(Incident.id).where(
                Incident.kind == "secret_exposure",
                Incident.subject == subject,
                Incident.status == "open",
            )
        )
        if exists is not None:
            return
        db.add(
            Incident(
                kind="secret_exposure",
                subject=subject,
                summary="A request carried a value that looks like a secret; it was refused",
                details={
                    "field": field,
                    "pattern": pattern,
                    "request_id": getattr(request.state, "request_id", None),
                },
            )
        )
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()  # another request opened it first
