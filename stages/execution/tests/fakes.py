"""A Platform that also serves runner jobs from a script."""

from __future__ import annotations

import json

import httpx
from logos_contract import JobRequest, JobResult, JobState
from logos_engine.testing import FakePlatform


class JobScript:
    """Answers job submits and polls. Each submit takes the next scripted result; a poll returns
    that result as a finished job."""

    def __init__(
        self,
        platform: FakePlatform,
        results: list[JobResult],
        seal_status: int = 201,
        seal_code: str | None = None,
    ):
        self.results = list(results)
        self.requests: list[JobRequest] = []
        self.seals: list[dict] = []
        self.seal_status = seal_status
        self.seal_code = seal_code
        self._inner = platform.transport
        platform.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/cb")
        if request.method == "POST" and path == "/jobs":
            self.requests.append(JobRequest.model_validate(json.loads(request.content)))
            return httpx.Response(202, json={"job_id": f"job-{len(self.requests)}"})
        if request.method == "POST" and path == "/bundle-seal":
            self.seals.append(json.loads(request.content))
            if self.seal_status >= 400:
                return httpx.Response(self.seal_status, json={"code": self.seal_code})
            ids = [f"bs-{i + 1}" for i, _ in enumerate(self.seals[-1]["bundles"])]
            return httpx.Response(self.seal_status, json={"bundle_seal_ids": ids})
        if request.method == "GET" and path.startswith("/jobs/"):
            number = int(path.removeprefix("/jobs/job-"))
            state = JobState(
                job_id=f"job-{number}", state="finished", result=self.results[number - 1]
            )
            return httpx.Response(200, json=state.model_dump(mode="json", by_alias=True))
        return self._inner.handle_request(request)
