"""Run a runner job through the Platform and wait for its result."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from logos_contract import JobRequest, JobResult, PauseReason

from .publish import PlatformClient
from .store import encode, sha256, write_atomic

JOB_FILE = "job.json"


def _saved_id(path: Path, request_sha256: str) -> str | None:
    try:
        saved = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if isinstance(saved, dict) and saved.get("request_sha256") == request_sha256:
        job_id = saved.get("job_id")
        return job_id if isinstance(job_id, str) else None
    return None


def saved_job_id(step_dir: Path, request: JobRequest) -> str | None:
    return _saved_id(step_dir / JOB_FILE, _request_hash(request))


def _request_hash(request: JobRequest) -> str:
    return sha256(encode(request.model_dump(mode="json", by_alias=True)))


def _failed(error: str) -> JobResult:
    return JobResult(status="failed_technical", error=error, runner_version="")


async def run_job(
    platform: PlatformClient,
    step_dir: Path,
    request: JobRequest,
    *,
    poll_seconds: float,
    timeout_seconds: float,
    checkpoint: Callable[[], None],
    request_pause: Callable[[PauseReason], None] | None = None,
    fresh: bool = False,
) -> JobResult:
    """Submit ``request`` (or reuse the job id saved in the step directory for the same request),
    then poll until it finishes. ``fresh`` submits a new job even when one is saved: a retry
    after a failed job. A job whose runner is offline asks ``request_pause`` for a pause with
    reason ``runner_offline``; the next ``checkpoint`` raises it and the saved job id survives.
    A Local Node review can wait without a deadline. Other waits past ``timeout_seconds`` return a
    failed_technical result."""
    path = step_dir / JOB_FILE
    digest = _request_hash(request)
    job_id = None if fresh else _saved_id(path, digest)
    if job_id is None:
        job_id = await platform.submit_job(request)
        write_atomic(path, encode({"job_id": job_id, "request_sha256": digest}))
    loop = asyncio.get_running_loop()
    deadline: float | None = loop.time() + timeout_seconds
    try:
        while True:
            checkpoint()
            if deadline is None:
                state = await platform.get_job(job_id)
            else:
                async with asyncio.timeout(max(0, deadline - loop.time())):
                    state = await platform.get_job(job_id)
            if state.state == "finished":
                return state.result or _failed("missing result in poll")
            if state.waiting == "node_review":
                # Human review on the Local Node has no fixed response time.
                deadline = None
            if state.waiting == "runner_offline" and request_pause is not None:
                request_pause(PauseReason.runner_offline)
                checkpoint()
            if deadline is None:
                await asyncio.sleep(poll_seconds)
            else:
                async with asyncio.timeout(max(0, deadline - loop.time())):
                    await asyncio.sleep(poll_seconds)
    except TimeoutError:
        return _failed("timeout in poll")
