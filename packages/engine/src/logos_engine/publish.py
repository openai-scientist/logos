"""The engine's side of the Platform callback: events, artifact upload, input download."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from collections.abc import Awaitable, Callable
from urllib.parse import urljoin, urlsplit

import httpx
from logos_contract import (
    ArtifactMeta,
    ArtifactRef,
    DatasetImport,
    EnvelopeEntry,
    EnvelopeReceipt,
    EventBatch,
    EventEnvelope,
    JobRequest,
    JobState,
    UnsealRequest,
    UnsealResult,
)
from logos_contract.artifacts import ProjectViews
from logos_contract.paths import (
    CALLBACK_ARTIFACTS,
    CALLBACK_DATASET_IMPORT,
    CALLBACK_ENVELOPE,
    CALLBACK_EVENTS,
    CALLBACK_JOB,
    CALLBACK_JOBS,
    CALLBACK_PROJECT_VIEW,
    CALLBACK_UNSEAL,
    SERVICE_KEY_HEADER,
)

from .store import sha256

IMPORT_TIMEOUT_SECONDS = 300  # the Platform downloads the file before it answers
STAGE_CLOSED = "STAGE_CLOSED"
EVENT_GAP = "EVENT_GAP"


class PlatformError(RuntimeError):
    """The Platform could not be reached or refused a request; ``code`` is the refusal's code."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class PlatformClosed(PlatformError):
    """The Platform closed this stage run: stop delivering and cancel local work."""


class EnvelopeRefused(PlatformError):
    """The Platform refused an envelope post or an unseal; ``code`` says why (LOCK_UNKNOWN,
    ENVELOPE_CLOSED, ENTRIES_MISSING, UNSEAL_TOO_EARLY) and ``message`` tells what to do."""

    def __init__(self, code: str, message: str, detail: dict | None = None) -> None:
        super().__init__(message, code=code)
        self.message = message
        #: The structured facts of the refusal (``missing_entry_ids`` of ENTRIES_LEFT_OUT), if any.
        self.detail = detail or {}


_READ_TYPES = {".md": "text/markdown", ".csv": "text/csv", ".json": "application/json"}


def media_type(name: str) -> str:
    # the types the disclosure rule reads are named here, not left to the host's registry
    for ending, fixed in _READ_TYPES.items():
        if name.endswith(ending):
            return fixed
    guessed, _ = mimetypes.guess_type(name)
    return guessed or "application/octet-stream"


def _code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


class PlatformClient:
    def __init__(
        self,
        callback_url: str,
        service_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        attempts: int = 4,
        base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.base = callback_url.rstrip("/")
        self.attempts = attempts
        self.base_delay = base_delay
        self._sleep = sleep
        self._key = service_key
        self._client = httpx.AsyncClient(transport=transport, timeout=30)

    async def aclose(self) -> None:
        await self._client.aclose()

    def __repr__(self) -> str:
        return f"PlatformClient({self.base!r})"

    async def _send(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Retry network errors, 429 and 5xx with backoff; return any other response."""
        headers = {}
        if self._same_origin(url):  # the service key goes to the Platform only
            headers[SERVICE_KEY_HEADER] = self._key
        failure = "no attempt made"
        for attempt in range(self.attempts):
            try:
                response = await self._client.request(method, url, headers=headers, **kwargs)
            except httpx.HTTPError as exc:
                failure = type(exc).__name__
            else:
                if response.status_code != 429 and response.status_code < 500:
                    return response
                failure = f"HTTP {response.status_code}"
            if attempt < self.attempts - 1:
                await self._sleep(self.base_delay * 2**attempt)
        raise PlatformError(f"Platform request {method} {urlsplit(url).path} failed: {failure}")

    def _same_origin(self, url: str) -> bool:
        a, b = urlsplit(self.base), urlsplit(url)
        return (a.scheme, a.netloc) == (b.scheme, b.netloc)

    def _reject(self, path: str, response: httpx.Response) -> PlatformError:
        code = _code(response)
        if response.status_code == 409 and code == STAGE_CLOSED:
            return PlatformClosed("Platform closed the stage run")
        return PlatformError(
            f"Platform rejected {path}: HTTP {response.status_code} {code or ''}", code=code
        )

    async def post_events(self, events: list[EventEnvelope]) -> int | None:
        """Deliver one ordered batch. None when accepted; the Platform's ``delivered_seq`` when
        it reports a gap (resend after that sequence)."""
        body = EventBatch(events=events).model_dump(mode="json", by_alias=True)
        response = await self._send("POST", self.base + CALLBACK_EVENTS, json=body)
        if response.status_code == 200:
            return None
        if response.status_code == 409 and _code(response) == EVENT_GAP:
            seq = response.json().get("delivered_seq")
            if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
                return seq
        raise self._reject(CALLBACK_EVENTS, response)

    async def push_artifact(self, meta: ArtifactMeta, content: bytes) -> str:
        meta_json = json.dumps(meta.model_dump(mode="json", by_alias=True))
        response = await self._send(
            "POST",
            self.base + CALLBACK_ARTIFACTS,
            files={
                "meta": (None, meta_json, "application/json"),
                "file": (meta.filename, content, meta.media_type),
            },
        )
        if response.status_code != 201:
            raise self._reject(CALLBACK_ARTIFACTS, response)
        try:
            return str(response.json()["artifact_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise PlatformError("Platform artifact response has no artifact_id") from exc

    async def download(self, url: str, expected_sha256: str) -> bytes:
        response = await self._send("GET", urljoin(self.base + "/", url))
        if response.status_code != 200:
            raise PlatformError(f"input artifact download failed: HTTP {response.status_code}")
        if sha256(response.content) != expected_sha256.lower():
            raise PlatformError("input artifact does not match its sha256")
        return response.content

    async def import_dataset(self, body: DatasetImport) -> ArtifactRef:
        """Ask the Platform to fetch a public dataset into this run. A refusal carries the
        Platform's error code in the raised message (IMPORT_HOST_NOT_ALLOWED, RUN_HAS_DATASET)."""
        response = await self._send(
            "POST",
            self.base + CALLBACK_DATASET_IMPORT,
            json=body.model_dump(mode="json"),
            timeout=IMPORT_TIMEOUT_SECONDS,
        )
        if response.status_code not in (200, 201):
            raise self._reject(CALLBACK_DATASET_IMPORT, response)
        try:
            return ArtifactRef.model_validate(response.json())
        except ValueError as exc:
            raise PlatformError("Platform dataset import answer is malformed") from exc

    async def submit_job(self, request: JobRequest) -> str:
        """Queue a runner job under this stage run; returns the job id."""
        body = request.model_dump(mode="json", by_alias=True)
        response = await self._send("POST", self.base + CALLBACK_JOBS, json=body)
        if response.status_code not in (200, 201, 202):
            raise self._reject(CALLBACK_JOBS, response)
        try:
            return str(response.json()["job_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise PlatformError("Platform job response has no job_id") from exc

    async def get_job(self, job_id: str) -> JobState:
        """The state of a job this stage run submitted."""
        path = CALLBACK_JOB.format(job_id=job_id)
        response = await self._send("GET", self.base + path)
        if response.status_code != 200:
            raise self._reject(CALLBACK_JOB, response)
        try:
            return JobState.model_validate(response.json())
        except ValueError as exc:
            raise PlatformError("Platform job state is malformed") from exc

    def _refused(self, path: str, response: httpx.Response) -> PlatformError:
        code = _code(response)
        if response.status_code == 409 and code and code != STAGE_CLOSED:
            try:
                body = response.json()
                message = body.get("message")
                detail = body.get("detail")
            except ValueError:
                message, detail = None, None
            return EnvelopeRefused(
                code,
                message if isinstance(message, str) else code,
                detail if isinstance(detail, dict) else None,
            )
        return self._reject(path, response)

    async def project_view(self) -> ProjectViews:
        """The project's records as they stand now, as this stage may see them."""
        response = await self._send("GET", self.base + CALLBACK_PROJECT_VIEW)
        if response.status_code != 200:
            raise self._reject(CALLBACK_PROJECT_VIEW, response)
        try:
            return ProjectViews.model_validate(response.json())
        except ValueError as exc:
            raise PlatformError("Platform project view is malformed") from exc

    async def post_envelope(self, entry: EnvelopeEntry) -> EnvelopeReceipt:
        """Put one program result into the Platform's envelope."""
        body = entry.model_dump(mode="json", by_alias=True)
        response = await self._send("POST", self.base + CALLBACK_ENVELOPE, json=body)
        if response.status_code not in (200, 201):
            raise self._refused(CALLBACK_ENVELOPE, response)
        try:
            return EnvelopeReceipt.model_validate(response.json())
        except ValueError as exc:
            raise PlatformError("Platform envelope answer is malformed") from exc

    async def unseal(self, request: UnsealRequest) -> UnsealResult:
        """Ask the Platform to release every result of the lock at once."""
        body = request.model_dump(mode="json", by_alias=True)
        response = await self._send("POST", self.base + CALLBACK_UNSEAL, json=body)
        if response.status_code not in (200, 201):
            raise self._refused(CALLBACK_UNSEAL, response)
        try:
            return UnsealResult.model_validate(response.json())
        except ValueError as exc:
            raise PlatformError("Platform unseal answer is malformed") from exc
