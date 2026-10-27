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
from logos_runner.datasets import DatasetList
from logos_runner.disclosure import disclose
from logos_runner.execute import agent_trial, dry_run, execute
from logos_runner.explore import explore
from logos_runner.firewall import TableNames, check
from logos_runner.profile import Tails, count, profile
from logos_runner.sandbox import Sandbox
from logos_runner.settings import Settings
from logos_runner.table import table

log = logging.getLogger("logos_runner")

#: Seconds to wait after a failed call to the Platform before the next claim.
RETRY_SECONDS = 5.0
#: The Platform holds a claim open for up to two minutes; the read timeout is longer.
CLAIM_READ_TIMEOUT = 150.0


def make_client(settings: Settings) -> httpx.Client:
    headers = (
        {"Authorization": f"Bearer {settings.token}"}
        if settings.local
        else {wire.SERVICE_KEY_HEADER: settings.service_key}
    )
    return httpx.Client(
        base_url=settings.platform_url,
        headers=headers,
        timeout=httpx.Timeout(30.0, read=CLAIM_READ_TIMEOUT),
    )


def _failure(error: str) -> JobResult:
    return JobResult(status="failed_technical", error=error, runner_version=__version__)


def _phase_error(error: Exception, phase: str) -> JobResult:
    return _failure(f"{type(error).__name__} in {phase}")


class Worker:
    """A cloud worker downloads each file into ``workdir``. A local runner, given the list of its
    ``datasets``, opens each file where it is and applies the dataset's disclosure level. An
    analysis an agent wrote runs in ``sandbox``; without one it is not computed."""

    def __init__(
        self,
        client: httpx.Client,
        workdir: Path | None = None,
        datasets: DatasetList | None = None,
        sandbox: Sandbox | None = None,
    ) -> None:
        self.client = client
        self.workdir = workdir
        self.datasets = datasets
        self.sandbox = sandbox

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
        if self.workdir is not None:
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
            return self._on_synthetic(request, lambda: dry_run(request))
        if request.kind == "agent_trial":
            return self._on_synthetic(request, lambda: agent_trial(request, self.sandbox))
        if request.kind not in ("execute", "profile", "count", "explore", "table"):
            return _failure("UnsupportedKind in claim")
        if self.datasets is not None:
            return self._compute_local(request)
        self.workdir.mkdir(parents=True, exist_ok=True)
        if request.kind == "profile":
            filename = request.profile.filename
        elif request.kind == "table":
            filename = request.table.filename
        else:
            filename = request.card.source.filename
        path = self.workdir / f"{job_id}-{Path(filename).name}"
        try:
            self._download(job_id, path)
        except Exception as error:  # the job ends with a technical failure, the loop goes on
            path.unlink(missing_ok=True)
            return _phase_error(error, "download")
        try:
            return self._on_file(request, path)
        finally:
            path.unlink(missing_ok=True)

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
        """Compute, check and, for a local dataset, apply its disclosure level."""
        phase = "execute"
        tails: Tails = {}
        names: TableNames | None = None
        try:
            if request.kind == "profile":
                result, tails = profile(request, path)
            elif request.kind == "count":
                result = count(request, path)
            elif request.kind == "explore":
                result = explore(request, path)
            elif request.kind == "table":
                result, names = table(request, path)
            else:
                result = execute(request, path, self.sandbox)
            phase = "firewall"
            result = check(result, request, names)
            if self.datasets is not None:
                phase = "disclosure"
                result = disclose(result, request, tails)
            return result
        except Exception as error:  # the job ends with a technical failure, the loop goes on
            return _phase_error(error, phase)

    def _on_synthetic(self, request: JobRequest, compute: Callable[[], JobResult]) -> JobResult:
        """Run the spec on a synthetic copy of the card; no data file is requested."""
        phase = "execute"
        try:
            result = compute()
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
