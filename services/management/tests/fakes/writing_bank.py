"""A writing bank served from saved answers of the real one (release 2026.11.7).

The saved context keeps two sections of its blueprint; the real one is about a megabyte.
"""

import json
import re
from pathlib import Path
from typing import Any

import httpx
from logos_contract.artifacts.writing_bank import FRAME_COLLECTIONS
from pydantic import SecretStr

from management.research.writing_bank.client import WritingBankClient

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "writing_bank"
BASE_URL = "https://bank.example.com"
KEY = "test-only-writing-bank-key"
RELEASE_FIELDS = ("release", "date", "notes", "includesDrafts", "contentHash")
#: What a Worker deployed without its commit says (logos spec 11, WB-915).
UNKNOWN_COMMIT = "unknown"
_JOURNAL = re.compile(r"^/logos/v1/journals/([^/]+)$")
_CONTEXT = re.compile(r"^/logos/v1/journals/([^/]+)/contexts/([^/]+)$")
COLLECTIONS = set(FRAME_COLLECTIONS)
_LIBRARY = re.compile(r"^/logos/v1/library(?:/([^/]+))?(?:/([^/]+))?$")


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeWritingBank:
    """Answers like the bank's Platform API. A test may publish a new release, take the bank
    down (`down` = "refused" or "timeout"), and see every request it was sent."""

    def __init__(self) -> None:
        self.release = {key: fixture("release.json")[key] for key in RELEASE_FIELDS}
        self.release["bankCommit"] = UNKNOWN_COMMIT
        self.down: str | None = None
        #: Fields a test adds to every context body, as a newer bank release would send them.
        self.context_extra: dict[str, Any] = {}
        #: The collections a snapshot takes only when the bank serves them; this bank serves none
        #: of them until a test says so, as a bank released before them.
        self.optional: set[str] = set()
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def publish(self, release: str, bank_commit: str | None = None) -> None:
        self.release = {
            **self.release,
            "release": release,
            "contentHash": f"hash-{release}",
            **({"bankCommit": bank_commit} if bank_commit else {}),
        }

    def asked(self, path: str) -> int:
        return sum(request.url.path == path for request in self.requests)

    def client(self, *, ttl: float = 600, clock=None, key: str | None = KEY) -> WritingBankClient:
        return WritingBankClient(
            base_url=BASE_URL,
            key=SecretStr(key) if key else None,
            timeout_seconds=5,
            release_ttl_seconds=ttl,
            transport=self.transport,
            **({"clock": clock} if clock else {}),
        )

    def _body(self, path: str) -> dict[str, Any] | None:
        if path == "/logos/v1/release":
            return {}
        if path == "/logos/v1/journals":
            return fixture("journals.json")
        if path == "/logos/v1/checks":
            return fixture("checks.json")
        if found := _CONTEXT.match(path):
            name = f"context.{found[1]}.{found[2]}.json"
            if (FIXTURES / name).exists():
                return {**fixture(name), **self.context_extra}
            return None
        if found := _LIBRARY.match(path):
            parts = [part for part in (found[1], found[2]) if part]
            name = ".".join(["library", *parts]) + ".json"
            if (
                not (FIXTURES / name).exists()
                and len(parts) == 1
                and parts[0] in COLLECTIONS | self.optional
            ):
                # A bank with no saved answer for it: one entry, enough to stand for the bank.
                return {
                    "collection": parts[0],
                    "items": [{"id": f"{parts[0]}.example", "status": "approved"}],
                }
        elif found := _JOURNAL.match(path):
            name = f"journal.{found[1]}.json"
        else:
            return None
        return fixture(name) if (FIXTURES / name).exists() else None

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(
                401, json={"error": "unauthenticated", "message": "A valid key is required."}
            )
        body = self._body(request.url.path)
        if body is None:
            return httpx.Response(404, json={"error": "not_found", "message": "No such entry."})
        etag = f'"{self.release["contentHash"]}:{request.url.path}"'
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304, headers={"ETag": etag})
        return httpx.Response(200, json={**body, **self.release}, headers={"ETag": etag})
