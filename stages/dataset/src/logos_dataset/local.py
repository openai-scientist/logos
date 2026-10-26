"""The local path: a dataset that stays on the researcher's machine is read by a runner there.

The stage sends jobs and gets aggregates back; it never sees a row. The Platform puts the
dataset's facts in ``params["dataset"]``; ``storage == "local"`` marks the local path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from logos_contract import (
    PLATFORM_DATASET,
    JobRequest,
    JobResult,
    ProfileAsk,
    ProfileOptions,
    Recomputed,
)
from logos_contract.artifacts import DataCard, Variable
from logos_contract.jobs import JobKind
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


def has_dataset(ctx: RunContext) -> bool:
    """The run has a dataset: uploaded to the Platform or kept on a runner's machine."""
    return bool(dataset_info(ctx)) or ctx.input(PLATFORM_DATASET) is not None


def profile_options(settings: DatasetSettings) -> ProfileOptions:
    return ProfileOptions.model_validate(
        {name: getattr(settings, name) for name in ProfileOptions.model_fields}
    )


def _request(ctx: RunContext, kind: JobKind, **fields: Any) -> JobRequest:
    info = dataset_info(ctx)
    return JobRequest(
        kind=kind,
        dataset_version_id=info.get("dataset_version_id") or "",
        snapshot_sha256=info.get("sha256") or "",
        **fields,
    )


def profile_request(ctx: RunContext, variables: list[Variable] | None = None) -> JobRequest:
    """Profile the whole file, or recompute the summaries of ``variables``."""
    ask = ProfileAsk(
        options=profile_options(ctx.settings),
        filename=dataset_info(ctx).get("original_filename") or "",
        variables=variables or [],
    )
    return _request(ctx, "profile", profile=ask)


def count_request(ctx: RunContext, card: DataCard, groups: list[list[str]]) -> JobRequest:
    return _request(ctx, "count", card=card, count=groups)


def run_job(ctx: RunContext, request: JobRequest) -> JobResult:
    """Run a job on the researcher's runner; a job that did not finish ends the step."""
    timeout = ctx.settings.local_job_timeout_seconds
    result = ctx.run_job_blocking(request, timeout_seconds=timeout)
    if result.status == "failed_technical" and result.error != "timeout in poll":
        # a rerun of the step would find the same failed job: ask the runner once more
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


def profile(ctx: RunContext) -> JobResult:
    result = run_job(ctx, profile_request(ctx))
    if result.profile is None:
        raise StepError("RUNNER_FAILED", f"The runner sent no profile of the file. {_START_RUNNER}")
    return result


def counts(ctx: RunContext, card: DataCard, groups: list[list[str]]) -> list[int]:
    found = run_job(ctx, count_request(ctx, card, groups)).counts
    if found is None or len(found) != len(groups):
        raise StepError(
            "RUNNER_FAILED", f"The runner sent no complete-case counts. {_START_RUNNER}"
        )
    return found


class LocalTable:
    """The table of a local dataset, for a missing-value edit of a scale variable: the runner
    recomputes the summary and tells which edited codes occur in the column. One job answers
    both questions for one variable and one set of codes."""

    def __init__(self, ctx: RunContext):
        self._ctx = ctx
        self._done: dict[tuple[str, tuple[str, ...]], Recomputed] = {}

    def _recomputed(self, v: dict[str, Any], codes: list[str]) -> Recomputed:
        key = (v["name"], tuple(codes))
        if key not in self._done:
            variable = Variable.model_validate({**v, "missing_values": codes})
            result = run_job(self._ctx, profile_request(self._ctx, [variable]))
            match = next((r for r in result.recomputed or [] if r.name == variable.name), None)
            if match is None:
                raise StepError(
                    "RUNNER_FAILED",
                    f"The runner sent no summary of {variable.name}. {_START_RUNNER}",
                )
            self._done[key] = match
        return self._done[key]

    def absent(self, v: dict[str, Any], codes: list[str]) -> list[str]:
        return self._recomputed(v, codes).absent_codes

    def summary(self, v: dict[str, Any]):
        return self._recomputed(v, v["missing_values"]).summary
