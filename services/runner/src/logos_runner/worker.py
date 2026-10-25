"""The worker loop: claim a job from the Platform, read the data, compute, check, post.

One job at a time. The data file lives in the work folder only while its job runs."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import httpx
from logos_contract import JobRequest, JobResult
from logos_contract import paths as wire
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.execute import dry_run, execute
from logos_runner.firewall import check
from logos_runner.settings import Settings

log = logging.getLogger("logos_runner")

#: Seconds to wait after a failed call to the Platform before the next claim.
RETRY_SECONDS = 5.0
#: The Platform holds a claim open for up to two minutes; the read timeout is longer.
CLAIM_READ_TIMEOUT = 150.0


def make_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        base_url=settings.platform_url,
        headers={wire.SERVICE_KEY_HEADER: settings.service_key},
        timeout=httpx.Timeout(30.0, read=CLAIM_READ_TIMEOUT),
    )


def _failure(error: str) -> JobResult:
    return JobResult(status="failed_technical", error=error, runner_version=__version__)


def _phase_error(error: Exception, phase: str) -> JobResult:
    return _failure(f"{type(error).__name__} in {phase}")


class Worker:
    def __init__(self, client: httpx.Client, workdir: Path) -> None:
        self.client = client
        self.workdir = workdir

    def run_once(self) -> bool:
        """Claim and finish one job; False when the Platform had none."""
        response = self.client.post(wire.RUNNER_CLAIM)
        if response.status_code == 204:
            return False
        response.raise_for_status()
        body = response.json()
        job_id = str(UUID(body["job_id"]))
        try:
            request = JobRequest.model_validate(body["request"])
        except ValidationError as error:
            self._post(job_id, _phase_error(error, "claim"))
            return True
        self._post(job_id, self._compute(job_id, request))
        return True

    def run_forever(self, stop: Callable[[], bool] = lambda: False) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._clear_workdir()
        while not stop():
            try:
                self.run_once()
            except httpx.HTTPError as error:
                log.warning("Platform call failed: %s", type(error).__name__)
                time.sleep(RETRY_SECONDS)

    def _clear_workdir(self) -> None:
        """Remove the data files a crashed run left; the folder and anything inside a
        sub-folder stay."""
        for leftover in self.workdir.iterdir():
            if leftover.is_file():
                leftover.unlink(missing_ok=True)

    def _compute(self, job_id: str, request: JobRequest) -> JobResult:
        if request.kind == "dry_run":
            return self._dry_run(request)
        self.workdir.mkdir(parents=True, exist_ok=True)
        path = self.workdir / f"{job_id}-{Path(request.card.source.filename).name}"
        phase = "download"
        try:
            self._download(job_id, path)
            phase = "execute"
            result = execute(request, path)
            phase = "firewall"
            return check(result, request)
        except Exception as error:  # the job ends with a technical failure, the loop goes on
            return _phase_error(error, phase)
        finally:
            path.unlink(missing_ok=True)

    def _dry_run(self, request: JobRequest) -> JobResult:
        """Run the spec on a synthetic copy of the card; no data file is requested."""
        phase = "execute"
        try:
            result = dry_run(request)
            phase = "firewall"
            return check(result, request)
        except Exception as error:  # the job ends with a technical failure, the loop goes on
            return _phase_error(error, phase)

    def _download(self, job_id: str, path: Path) -> None:
        with self.client.stream("GET", wire.RUNNER_DATASET.format(job_id=job_id)) as response:
            response.raise_for_status()
            with path.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)

    def _post(self, job_id: str, result: JobResult) -> None:
        response = self.client.post(
            wire.RUNNER_RESULT.format(job_id=job_id),
            json=result.model_dump(mode="json", by_alias=True),
        )
        response.raise_for_status()
