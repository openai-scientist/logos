"""A Platform callback in memory: takes events and artifacts, serves input artifacts, runs jobs
through a handler the test gives and imports public datasets from a table of files."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.parser import BytesParser
from email.policy import default

import httpx
from logos_contract import (
    PLATFORM_DATASET,
    ArtifactMeta,
    EnvelopeEntry,
    EnvelopeReceipt,
    EventBatch,
    EventEnvelope,
    JobRequest,
    JobResult,
    UnsealRequest,
    UnsealResult,
)
from logos_contract.paths import SERVICE_KEY_HEADER
from pydantic import ValidationError

from .backoff import Backoff

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
LOCK_SCHEMA = "experiment_design.lock/v1"
PLAN_SCHEMA = "experiment_design.plan/v1"


def _json(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body)


class FakePlatform:
    def __init__(
        self,
        service_key: str = "test-service-key",
        settings: dict | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.service_key = service_key
        self.settings = dict(settings or {})  # sent as `settings` of the runs a harness creates
        self.callback_url = "http://platform.test/cb"
        self.events: list[EventEnvelope] = []
        self.artifacts: dict[str, tuple[ArtifactMeta, bytes]] = {}
        self.inputs: dict[str, bytes] = {}
        self.event_posts = 0
        self.fail_event_posts = 0  # answer this many event posts with 503
        self.stage_closed = False
        self.bad_key_requests = 0
        #: Computes a job when it is submitted; without one a submitted job is refused.
        self.job_handler: Callable[[JobRequest], JobResult] | None = None
        self.jobs: list[JobRequest] = []
        self._results: dict[str, JobResult] = {}
        #: The files a dataset import may fetch, by ``file_url``; a missing one is refused with
        #: ``IMPORT_DOWNLOAD_FAILED``. ``import_refusal`` refuses every import with that code.
        self.importable: dict[str, bytes] = {}
        self.import_refusal: str | None = None
        self.imports: list[dict] = []
        #: The Platform's own clock, for envelope receipts and the unseal time. The default only
        #: moves forward; a test passes its own to force an order.
        self.clock = clock or self._forward_clock
        self._last_tick = datetime.min.replace(tzinfo=UTC)
        self.input_schemas: dict[str, str] = {}
        #: Envelope entries by entry id, their receipt times and the unseal results.
        self.envelope: dict[str, EnvelopeEntry] = {}
        self.receipts: dict[str, str] = {}
        self.unseal_log: list[UnsealResult] = []
        self.transport = httpx.MockTransport(self._handle)

    # -- fixtures -----------------------------------------------------------------------

    def add_input(self, schema_id: str, content: bytes, artifact_id: str = "in-1") -> dict:
        """An input artifact the engine can download; returns the ArtifactRef wire dict."""
        self.inputs[artifact_id] = content
        self.input_schemas[artifact_id] = schema_id
        return {
            "artifact_id": artifact_id,
            "schema": schema_id,
            "version": 1,
            "sha256": hashlib.sha256(content).hexdigest(),
            "download_url": f"{self.callback_url}/inputs/{artifact_id}",
            "primary": True,
        }

    # -- reading what arrived -----------------------------------------------------------

    def types(self) -> list[str]:
        return [e.type for e in self.events]

    def of_type(self, type: str) -> list[EventEnvelope]:
        return [e for e in self.events if e.type == type]

    def artifact(self, artifact_id: str) -> tuple[ArtifactMeta, bytes]:
        return self.artifacts[artifact_id]

    async def wait_for(self, predicate: Callable[[], bool], timeout: float = 5.0) -> None:
        pause = Backoff()
        async with asyncio.timeout(timeout):
            while not predicate():
                await pause()

    # -- the Platform side of the contract ----------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get(SERVICE_KEY_HEADER) != self.service_key:
            self.bad_key_requests += 1
            return _json(401, {"code": "SERVICE_KEY_INVALID"})
        path = request.url.path.removeprefix("/cb")
        if request.method == "GET" and path.startswith("/inputs/"):
            data = self.inputs.get(path.removeprefix("/inputs/"))
            return httpx.Response(200, content=data) if data is not None else _json(404, {})
        if request.method == "POST" and path == "/events":
            return self._events(request)
        if request.method == "POST" and path == "/artifacts":
            return self._artifact(request)
        if request.method == "POST" and path == "/jobs":
            return self._submit(request)
        if request.method == "GET" and path.startswith("/jobs/"):
            return self._job(path.removeprefix("/jobs/"))
        if request.method == "POST" and path == "/dataset-import":
            return self._import(request)
        if request.method == "POST" and path == "/envelope":
            return self._envelope(request)
        if request.method == "POST" and path == "/unseal":
            return self._unseal(request)
        return _json(404, {"code": "NOT_FOUND"})

    def _forward_clock(self) -> datetime:
        self._last_tick = max(datetime.now(UTC), self._last_tick + timedelta(microseconds=1))
        return self._last_tick

    def _input_object(self, schema_id: str, **match: str) -> dict | None:
        """The JSON of an input of this schema whose fields equal ``match``."""
        for artifact_id, found in self.input_schemas.items():
            if found != schema_id:
                continue
            body = json.loads(self.inputs[artifact_id])
            if all(body.get(key) == value for key, value in match.items()):
                return body
        return None

    def _lock_known(self, lock_id: str, spec_hash: str) -> bool:
        return self._input_object(LOCK_SCHEMA, id=lock_id, spec_hash=spec_hash) is not None

    def _refuse(self, code: str, message: str) -> httpx.Response:
        return _json(409, {"code": code, "message": message})

    def _envelope(self, request: httpx.Request) -> httpx.Response:
        try:
            entry = EnvelopeEntry.model_validate(json.loads(request.content))
        except ValidationError:
            return _json(422, {"code": "ENVELOPE_ENTRY_INVALID"})
        if not self._lock_known(entry.lock_id, entry.spec_hash):
            return self._refuse("LOCK_UNKNOWN", "No lock with this id and spec hash was sent.")
        if self.unseal_log:
            return self._refuse("ENVELOPE_CLOSED", "The results were already unsealed.")
        if entry.entry_id not in self.receipts:  # a retried post keeps its first receipt
            self.receipts[entry.entry_id] = self.clock().strftime(TIME_FORMAT)
            self.envelope[entry.entry_id] = entry
        receipt = EnvelopeReceipt(
            entry_id=entry.entry_id, received_at=self.receipts[entry.entry_id]
        )
        return _json(200, receipt.model_dump(mode="json"))

    def _unseal(self, request: httpx.Request) -> httpx.Response:
        body = UnsealRequest.model_validate(json.loads(request.content))
        if not self._lock_known(body.lock_id, body.spec_hash):
            return self._refuse("LOCK_UNKNOWN", "No lock with this id and spec hash was sent.")
        if self.unseal_log:
            return _json(200, self.unseal_log[0].model_dump(mode="json"))
        plan = self._input_object(PLAN_SCHEMA) or {}
        expected = [h["program"]["experiment_id"] for h in plan.get("hypotheses", [])]
        confirmatory = {
            entry_id: self.receipts[entry_id]
            for entry_id, entry in self.envelope.items()
            if entry.kind == "confirmatory"
        }
        missing = [entry_id for entry_id in expected if entry_id not in confirmatory]
        if missing:
            return self._refuse(
                "ENTRIES_MISSING", "No confirmatory result for: " + ", ".join(missing) + "."
            )
        now = self.clock().strftime(TIME_FORMAT)
        last = max(confirmatory.values(), default=None)
        if last is not None and now <= last:
            return self._refuse(
                "UNSEAL_TOO_EARLY",
                "The unseal request is not later than the last confirmatory result.",
            )
        result = UnsealResult(
            lock_id=body.lock_id,
            unsealed_at=now,
            last_confirmatory_at=last or now,
            approved_by=body.approved_by,
            entries=list(self.envelope.values()),
        )
        self.unseal_log.append(result)
        return _json(200, result.model_dump(mode="json"))

    def _submit(self, request: httpx.Request) -> httpx.Response:
        if self.job_handler is None:
            return _json(409, {"code": "JOB_NO_DATASET"})
        job = JobRequest.model_validate(json.loads(request.content))
        self.jobs.append(job)
        job_id = f"job-{len(self.jobs)}"
        self._results[job_id] = self.job_handler(job)
        return _json(201, {"job_id": job_id})

    def _job(self, job_id: str) -> httpx.Response:
        result = self._results.get(job_id)
        if result is None:
            return _json(404, {"code": "JOB_NOT_FOUND"})
        body = {"job_id": job_id, "state": "finished", "result": result.model_dump(mode="json")}
        return _json(200, body)

    def _import(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.imports.append(body)
        if self.import_refusal is not None:
            return _json(409, {"code": self.import_refusal})
        content = self.importable.get(body["file_url"])
        if content is None:
            return _json(502, {"code": "IMPORT_DOWNLOAD_FAILED"})
        artifact_id = f"import-{len(self.imports)}"
        return _json(201, self.add_input(PLATFORM_DATASET, content, artifact_id))

    def _events(self, request: httpx.Request) -> httpx.Response:
        self.event_posts += 1
        if self.stage_closed:
            return _json(409, {"code": "STAGE_CLOSED"})
        if self.fail_event_posts > 0:
            self.fail_event_posts -= 1
            return _json(503, {})
        batch = EventBatch.model_validate(json.loads(request.content))
        for event in batch.events:
            last = self.events[-1].source_seq if self.events else 0
            if event.source_seq <= last:
                continue  # at-least-once: duplicates are dropped
            if event.source_seq != last + 1:
                return _json(409, {"code": "EVENT_GAP", "delivered_seq": last})
            self.events.append(event)
        return _json(200, {"delivered_seq": self.events[-1].source_seq})

    def _artifact(self, request: httpx.Request) -> httpx.Response:
        raw = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
        message = BytesParser(policy=default).parsebytes(raw + request.content)
        parts = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        meta = ArtifactMeta.model_validate(json.loads(parts["meta"]))
        content = parts["file"]
        if hashlib.sha256(content).hexdigest() != meta.sha256.lower():
            return _json(422, {"code": "SHA256_MISMATCH"})
        artifact_id = f"art-{len(self.artifacts) + 1}"
        self.artifacts[artifact_id] = (meta, content)
        return _json(201, {"artifact_id": artifact_id})
