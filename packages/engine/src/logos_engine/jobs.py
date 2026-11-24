"""Run a runner job through the Platform and wait for its result."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from logos_contract import JobRequest, JobResult, PauseReason

from .publish import PlatformClient
from .store import encode, sha256, write_atomic

JOB_FILE = "job.json"
#: The error of a job that was not run because no runner is online and the caller did not wait.
NO_RUNNER = "no runner online"


def _saved_id(path: Path, request_sha256: str) -> str | None:
    try:
        saved = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if isinstance(saved, dict) and saved.get("request_sha256") == request_sha256:
        job_id = saved.get("job_id")
        return job_id if isinstance(job_id, str) else None
    return None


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
    on_offline: Literal["pause", "fail"] = "pause",
    queued_timeout_seconds: float | None = None,
) -> JobResult:
    """Submit ``request`` (or reuse the job id saved in the step directory for the same request),
    then poll until it finishes. ``fresh`` submits a new job even when one is saved: a retry
    after a failed job. A job whose runner is offline asks ``request_pause`` for a pause with
    reason ``runner_offline``; the next ``checkpoint`` raises it and the saved job id survives.
    With ``on_offline="fail"`` the caller cannot wait for a runner: such a job returns a
    failed_technical result with ``NO_RUNNER`` at once, and no pause is asked.
    ``timeout_seconds`` counts from the poll that first sees the job running (a runner claimed
    it); a job still queued behind others while a runner is online keeps waiting, for at most
    ``queued_timeout_seconds`` (no bound when None). A wait past either returns a failed_technical
    result."""
    path = step_dir / JOB_FILE
    digest = sha256(encode(request.model_dump(mode="json", by_alias=True)))
    job_id = None if fresh else _saved_id(path, digest)
    if job_id is None:
        job_id = await platform.submit_job(request)
        write_atomic(path, encode({"job_id": job_id, "request_sha256": digest}))
    try:
        async with asyncio.timeout(queued_timeout_seconds) as deadline:
            claimed = False
            while True:
                checkpoint()
                state = await platform.get_job(job_id)
                if state.state == "finished":
                    return state.result or _failed("missing result in poll")
                if state.state == "running" and not claimed:
                    claimed = True
                    deadline.reschedule(asyncio.get_running_loop().time() + timeout_seconds)
                if state.waiting == "runner_offline":
                    if on_offline == "fail":
                        return _failed(NO_RUNNER)
                    if request_pause is not None:
                        request_pause(PauseReason.runner_offline)
                        checkpoint()
                await asyncio.sleep(poll_seconds)
    except TimeoutError:
        return _failed("timeout in poll")
