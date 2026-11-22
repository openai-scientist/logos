"""The worker loop: claim a job from the Platform, read the data, compute, check, post.

One job at a time. The data file stays where the researcher keeps it."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import httpx
from logos_analysis.sandbox import DockerSandbox, Sandbox
from logos_contract import JobRequest, JobResult
from logos_contract import paths as wire
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.bundle import bundle
from logos_runner.datasets import DatasetList
from logos_runner.disclosure import disclose
from logos_runner.environment import recorded
from logos_runner.firewall import TableNames, check
from logos_runner.profile import Tails, profile
from logos_runner.settings import Settings
from logos_runner.table import table

log = logging.getLogger("logos_runner")

#: Seconds to wait after a failed call to the Platform before the next claim.
RETRY_SECONDS = 5.0
#: The Platform holds a claim open for up to two minutes; the read timeout is longer.
CLAIM_READ_TIMEOUT = 150.0


def make_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        base_url=settings.platform_url,
        headers={"Authorization": f"Bearer {settings.token}"},
        timeout=httpx.Timeout(30.0, read=CLAIM_READ_TIMEOUT),
    )


def _failure(error: str) -> JobResult:
    return JobResult(status="failed_technical", error=error, runner_version=__version__)


def _phase_error(error: Exception, phase: str) -> JobResult:
    return _failure(f"{type(error).__name__} in {phase}")


class Worker:
    """A local runner, given the list of its ``datasets``, opens each file where it is and applies
    the dataset's disclosure level."""

    def __init__(
        self, client: httpx.Client, datasets: DatasetList, sandbox: Sandbox | None = None
    ) -> None:
        self.client = client
        self.datasets = datasets
        self.sandbox = sandbox or DockerSandbox()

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
        self._post(job_id, self._compute_local(request))
        return True

    def run_forever(self, stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            try:
                self.run_once()
            except httpx.HTTPError as error:
                log.warning("Platform call failed: %s", type(error).__name__)
                time.sleep(RETRY_SECONDS)

    def _compute_local(self, request: JobRequest) -> JobResult:
        """Open the registered file where it is; it is never copied or deleted."""
        dataset = self.datasets.get(request.dataset_version_id)
        if dataset is None:
            return _failure("UnknownDataset in claim")
        path = Path(dataset.path)
        if not path.is_file():
            return JobResult(status="snapshot_changed", runner_version=__version__)
        return self._on_file(request, path)

    def _on_file(self, request: JobRequest, path: Path) -> JobResult:
        """Compute, check and apply the dataset's disclosure level."""
        phase = "execute"
        tails: Tails = {}
        names: TableNames | None = None
        try:
            if request.kind == "profile":
                result, tails = profile(request, path)
            elif request.kind == "bundle":
                result = bundle(request, path, self.sandbox)
            else:
                result, names = table(request, path)
            phase = "firewall"
            result = check(recorded(result), request, names)
            phase = "disclosure"
            return disclose(result, request, tails)
        except Exception as error:  # the job ends with a technical failure, the loop goes on
            return _phase_error(error, phase)

    def _post(self, job_id: str, result: JobResult) -> None:
        response = self.client.post(
            wire.RUNNER_RESULT.format(job_id=job_id),
            json=result.model_dump(mode="json", by_alias=True),
        )
        response.raise_for_status()
