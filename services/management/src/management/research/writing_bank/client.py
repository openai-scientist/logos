"""Reads the writing bank, the source of truth for journals and their writing content.

The bank publishes its content in releases, and a body read for one release never changes, so
it is kept in memory until the bank moves to another release. The current release is asked for
at most once per trust window. When the bank cannot be reached, what is kept is served marked
stale; with nothing kept the read fails.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import SecretStr

from management.core.errors import APIError

RELEASE_PATH = "/logos/v1/release"
JOURNALS_PATH = "/logos/v1/journals"
#: The release fields every bank body starts with.
RELEASE_FIELDS = ("release", "date", "notes", "includesDrafts", "contentHash", "bankCommit")
# While the bank fails, the release it last gave is trusted this long before it is asked again,
# so a bank that is down costs one timeout per window instead of one per admin request.
RETRY_AFTER_FAILURE_SECONDS = 30


LIBRARY_PATH = "/logos/v1/library"
#: The kinds of convergence check a writing plan is held to.
CHECKS_PATH = "/logos/v1/checks"


def library_path(collection: str | None = None, entry_id: str | None = None) -> str:
    """The bank's library: every bank it serves, one bank's entries, or one entry with its links."""
    path = LIBRARY_PATH
    if collection is not None:
        path += f"/{quote(collection, safe='')}"
        if entry_id is not None:
            path += f"/{quote(entry_id, safe='')}"
    return path


def journal_path(journal_id: str) -> str:
    return f"{JOURNALS_PATH}/{quote(journal_id, safe='')}"


def context_path(journal_id: str, context_id: str) -> str:
    return f"{journal_path(journal_id)}/contexts/{quote(context_id, safe='')}"


def not_configured() -> APIError:
    return APIError(
        503,
        "WRITING_BANK_NOT_CONFIGURED",
        "The writing bank is not configured. Set WRITING_BANK_URL and WRITING_BANK_KEY on the "
        "Platform, then try again.",
    )


#: Said after a failure that passes on its own, such as a timeout.
RETRY = "Try again in a few minutes."
#: Said after a failure that waiting does not fix.
CHECK_KEY = "Check that WRITING_BANK_KEY on the Platform is the key whose hash is set on the bank."
CHECK_URL = "Check WRITING_BANK_URL, and that the bank there is a version with the Platform API."


def unavailable(message: str, advice: str = RETRY) -> APIError:
    return APIError(502, "WRITING_BANK_UNAVAILABLE", f"{message} {advice}")


def not_found() -> APIError:
    return APIError(
        404,
        "WRITING_BANK_NOT_FOUND",
        "The writing bank has no such journal or research context. Reload the list.",
    )


def release_view(body: dict[str, Any] | None) -> dict[str, Any] | None:
    """The release as the Platform's own responses show it."""
    if body is None:
        return None
    return {
        "release": body.get("release"),
        "date": body.get("date"),
        "notes": body.get("notes"),
        "includes_drafts": body.get("includesDrafts"),
        "content_hash": body.get("contentHash"),
        # The bank commit the Worker was built from: parity cases are tied to it (logos spec 11,
        # WB-915). None from a bank that does not say.
        "bank_commit": body.get("bankCommit"),
    }


class _Down(Exception):
    """The bank could not be read; the message says why in plain words, the advice what to do."""

    def __init__(self, message: str, advice: str = RETRY) -> None:
        super().__init__(message)
        self.advice = advice


@dataclass(slots=True)
class _Kept:
    etag: str | None
    body: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BankRead:
    body: dict[str, Any]
    #: The release the body belongs to, in the Platform's own shape.
    release: dict[str, Any]
    #: True when the bank could not be asked and the body is what was kept.
    stale: bool


class WritingBankClient:
    def __init__(
        self,
        *,
        base_url: str | None,
        key: SecretStr | None,
        timeout_seconds: float,
        release_ttl_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.base_url = base_url.rstrip("/") if base_url else None
        self._key = key
        self._timeout = timeout_seconds
        self._ttl = release_ttl_seconds
        self.transport = transport
        self._clock = clock
        self._release: _Kept | None = None
        self._asked_at: float | None = None
        self._bodies: dict[tuple[str, str], _Kept] = {}
        #: When the bank was last asked for its release, whatever it answered.
        self.checked_at: datetime | None = None
        #: Why the last time the bank was asked failed; empty after a success.
        self.error: APIError | None = None

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self._key)

    @property
    def stale(self) -> bool:
        return self.error is not None and self._release is not None

    @property
    def known_release(self) -> dict[str, Any] | None:
        return release_view(self._release.body) if self._release else None

    async def release(self, *, force: bool = False) -> tuple[dict[str, Any], bool]:
        """The current release and whether it is stale. `force` asks the bank now."""
        if not self.configured:
            raise not_configured()
        window = RETRY_AFTER_FAILURE_SECONDS if self.error else self._ttl
        if (
            not force
            and self._release is not None
            and self._asked_at is not None
            and self._clock() - self._asked_at < min(window, self._ttl)
        ):
            return self.known_release, self.stale
        self._asked_at = self._clock()
        self.checked_at = datetime.now(UTC)
        try:
            fresh = await self._get(
                RELEASE_PATH,
                self._release.etag if self._release else None,
                # The bank answers 404 here only when it has no API for the Platform at all.
                missing=_Down(
                    "The writing bank at this address has no API for the Platform.", CHECK_URL
                ),
            )
        except _Down as exc:
            self.error = unavailable(str(exc), exc.advice)
            if self._release is None:
                raise self.error from None
            return self.known_release, True
        self.error = None
        if fresh is not None:
            self._adopt(fresh)
        return self.known_release, False

    async def read(self, path: str) -> BankRead:
        """One bank body for the current release, from memory when it was read before."""
        release, stale = await self.release()
        kept = self._bodies.get((release["release"], path))
        if kept is not None:
            return BankRead(kept.body, release, stale)
        try:
            fresh = await self._get(path, None, missing=not_found())
        except _Down as exc:
            raise unavailable(str(exc), exc.advice) from None
        if fresh is None:
            raise unavailable("The writing bank sent an empty answer.")
        # Every body names its release, so a body read is also an answer about the release.
        if fresh.body.get("release") != release["release"]:
            # The bank moved to another release since it was last asked: follow it now rather
            # than keep a body under a release it does not belong to.
            self._adopt(_Kept(None, {field: fresh.body.get(field) for field in RELEASE_FIELDS}))
        self._asked_at, self.checked_at, self.error = self._clock(), datetime.now(UTC), None
        release = self.known_release
        self._bodies[(release["release"], path)] = fresh
        return BankRead(fresh.body, release, False)

    def _adopt(self, fresh: _Kept) -> None:
        """Take a release as current and drop every body kept for another one."""
        current = fresh.body.get("release")
        if not isinstance(current, str) or not current:
            raise unavailable("The writing bank sent a release without an id.")
        self._release = fresh
        self._bodies = {key: kept for key, kept in self._bodies.items() if key[0] == current}

    async def _get(self, path: str, etag: str | None, *, missing: Exception) -> _Kept | None:
        """GET one bank path. None means the body is unchanged since `etag`."""
        headers = {
            "Authorization": f"Bearer {self._key.get_secret_value()}",
            "Accept": "application/json",
        }
        if etag:
            headers["If-None-Match"] = etag
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self._timeout, transport=self.transport
            ) as client:
                response = await client.get(path, headers=headers)
        except httpx.TimeoutException:
            raise _Down("The writing bank did not answer in time.") from None
        except httpx.HTTPError:
            raise _Down("The writing bank could not be reached.") from None
        if response.status_code == 304 and etag:
            return None
        if response.status_code == 404:
            raise missing
        if response.status_code in (401, 403):
            raise _Down("The writing bank refused the Platform's key.", CHECK_KEY)
        if response.status_code != 200:
            raise _Down(f"The writing bank answered with an error ({response.status_code}).")
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise _Down("The writing bank sent an answer that is not a JSON object.")
        return _Kept(response.headers.get("etag"), body)


def build_writing_bank_client(settings) -> WritingBankClient:
    return WritingBankClient(
        base_url=settings.writing_bank_url,
        key=settings.writing_bank_key,
        timeout_seconds=settings.writing_bank_timeout_seconds,
        release_ttl_seconds=settings.writing_bank_release_ttl_seconds,
    )
