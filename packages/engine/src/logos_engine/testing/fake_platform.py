"""A Platform callback in memory: takes events and artifacts, serves input artifacts, runs jobs
through a handler the test gives and imports public datasets from a table of files."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import default

import httpx
from logos_contract import (
    PLATFORM_DATASET,
    ArtifactMeta,
    EventBatch,
    EventEnvelope,
    JobRequest,
    JobResult,
)
from logos_contract.paths import SERVICE_KEY_HEADER


def _json(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body)


class FakePlatform:
    def __init__(self, service_key: str = "test-service-key", settings: dict | None = None):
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
        self.transport = httpx.MockTransport(self._handle)

    # -- fixtures -----------------------------------------------------------------------

    def add_input(self, schema_id: str, content: bytes, artifact_id: str = "in-1") -> dict:
        """An input artifact the engine can download; returns the ArtifactRef wire dict."""
        self.inputs[artifact_id] = content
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
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(0.01)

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
        return _json(404, {"code": "NOT_FOUND"})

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
