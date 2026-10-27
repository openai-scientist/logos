"""The local path: a dataset that stays on the researcher's machine is read by a runner there.

The stage sends jobs and gets aggregates back; it never sees a row. The Platform puts the
dataset's facts in ``params["dataset"]``; ``storage == "local"`` marks the local path. A ``profile``
job reads the file and profiles its columns; a ``table`` job answers the calls of
``logos_tables.ops`` over the file, the same code the engine runs over a file it holds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from logos_contract import JobRequest, JobResult, ProfileAsk, ProfileOptions, TableAsk
from logos_contract.jobs import ProfileResult
from logos_engine import RunContext, StepError

if TYPE_CHECKING:
    from logos_dataset.settings import DatasetSettings

_START_RUNNER = (
    "Start the runner on the machine that holds the file (logos-runner run), then run this "
    "stage again."
)
_REGISTER_AGAIN = (
    "The file changed after it was registered. Register it again with logos-runner add, then "
    "start a new run with it."
)


def dataset_info(ctx: RunContext) -> dict[str, Any]:
    return ctx.params.get("dataset") or {}


def is_local(ctx: RunContext) -> bool:
    return dataset_info(ctx).get("storage") == "local"


def profile_options(settings: DatasetSettings) -> ProfileOptions:
    return ProfileOptions.model_validate(
        {name: getattr(settings, name) for name in ProfileOptions.model_fields}
    )


def _request(ctx: RunContext, **fields: Any) -> JobRequest:
    info = dataset_info(ctx)
    return JobRequest(
        dataset_version_id=info.get("dataset_version_id") or "",
        snapshot_sha256=info.get("sha256") or "",
        **fields,
    )


def run_job(ctx: RunContext, request: JobRequest) -> JobResult:
    """Run a job on the researcher's runner; a job that did not finish raises ``StepError``."""
    timeout = ctx.settings.local_job_timeout_seconds
    result = ctx.run_job_blocking(request, timeout_seconds=timeout)
    if result.status == "failed_technical" and result.error != "timeout in poll":
        # a rerun would find the same failed job: ask the runner once more
        result = ctx.run_job_blocking(request, timeout_seconds=timeout, fresh=True)
    if result.status == "done":
        return result
    if result.status == "snapshot_changed":
        raise StepError("DATASET_CHANGED", _REGISTER_AGAIN)
    if result.error == "timeout in poll":
        raise StepError("RUNNER_OFFLINE", f"No runner answered in time. {_START_RUNNER}")
    raise StepError(
        "RUNNER_FAILED",
        f"The runner could not compute from the file ({result.error or 'no reason given'}). "
        f"{_START_RUNNER}",
    )


def profile(ctx: RunContext) -> ProfileResult:
    """The ingest report and the profiled columns of the whole file."""
    ask = ProfileAsk(
        options=profile_options(ctx.settings),
        filename=dataset_info(ctx).get("original_filename") or "",
    )
    result = run_job(ctx, _request(ctx, kind="profile", profile=ask))
    if result.profile is None:
        raise StepError("RUNNER_FAILED", f"The runner sent no profile of the file. {_START_RUNNER}")
    return result.profile


def table(ctx: RunContext, ask: TableAsk) -> list[dict[str, Any]]:
    """The answers of the runner to the calls of ``ask``, one per call."""
    found = run_job(ctx, _request(ctx, kind="table", table=ask)).table
    if found is None or len(found) != len(ask.calls):
        raise StepError("RUNNER_FAILED", f"The runner sent no complete answer. {_START_RUNNER}")
    return found
