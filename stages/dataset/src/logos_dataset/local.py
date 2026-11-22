"""The local path: a dataset that stays on the researcher's machine is read by a runner there.

The stage sends jobs and gets aggregates back; it never sees a row. The Platform puts the
dataset's facts in ``params["dataset"]``; ``storage == "local"`` marks the local path. A ``profile``
job reads the file and profiles its columns; a ``table`` job answers the calls of
``logos_tables.ops`` over the file, the same code the engine runs over a file it holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, get_args

from logos_contract import JobRequest, JobResult, ProfileAsk, ProfileOptions, TableAsk
from logos_contract.jobs import (
    DESIGN_NODE_FAMILY_FOR,
    LEAKAGE_NODE_FAMILY,
    NotComputed,
    ProfileResult,
    TableOp,
)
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

NODE_FAMILY_FOR = {
    "profile": "data_card",
    "quality": "table_quality",
    "keys": "key_uniqueness",
    "hash": "table_fingerprint",
    "complete": "complete_counts",
    "leakage": LEAKAGE_NODE_FAMILY,
    **DESIGN_NODE_FAMILY_FOR,
}
_CAPABILITY_MESSAGES = {
    "profile": "This Local Node cannot build a data card yet. Update the Local Node, then run "
    "this stage again.",
    "leakage": "This Local Node cannot screen for outcome leakage. Update the Local Node and "
    "its protected runtime, then rerun the Dataset stage.",
    "complete": "This Local Node cannot compute complete-case and split counts yet. Update its "
    "protected runtime, then run this stage again.",
    **{
        step: f"This Local Node cannot compute {step} yet. Update the Local Node and its "
        "protected runtime, then run this stage again."
        for step in DESIGN_NODE_FAMILY_FOR
    },
    **{
        step: f"This Local Node cannot compute {step} yet. Update the Local Node, then run "
        "this stage again."
        for step in ("quality", "keys", "hash")
    },
}
# Both axes are contract words, never runner text or dataset values.
_GAPS = {
    (step, reason): f"Not computed on the Local Node: {step} ({reason})."
    for step in ("profile", *get_args(TableOp))
    for reason in get_args(NotComputed)
}


@dataclass(frozen=True)
class NotComputedAnswer:
    """A fixed refusal reason, carrying no dataset value."""

    reason: NotComputed


def gap(step: str, answer: NotComputedAnswer) -> str:
    return _GAPS[step, answer.reason]


def is_gap(text: str) -> bool:
    return text in _GAPS.values()


def supports(ctx: RunContext, step: str) -> bool:
    info = dataset_info(ctx)
    caps = info.get("runner_capabilities")
    if caps is None:
        return step != "leakage" or not info.get("signed_local_node")
    family = NODE_FAMILY_FOR.get(step)
    if step == "leakage":
        return bool(caps.get("runtime_pin_sha256")) and any(
            f["family"] == family
            and f.get("kind") == "table"
            and f.get("op") == step
            and f.get("scopes") == ["exploration"]
            and f.get("max_calls") == 1
            for f in caps["families"]
        )
    return family is not None and any(f["family"] == family for f in caps["families"])


def require_capability(ctx: RunContext, step: str) -> None:
    if not supports(ctx, step):
        raise StepError("LOCAL_NODE_CAPABILITY", _CAPABILITY_MESSAGES[step])


def missing_core(step: str) -> StepError:
    return StepError("LOCAL_NODE_CAPABILITY", _CAPABILITY_MESSAGES[step])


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


def run_job(ctx: RunContext, request: JobRequest) -> JobResult | NotComputedAnswer:
    """Run a job; a scientific refusal is an answer, while a technical failure raises."""
    timeout = ctx.settings.local_job_timeout_seconds
    result = ctx.run_job_blocking(request, timeout_seconds=timeout)
    outdated_leakage = (
        result.status == "not_computed"
        and result.error == "unsupported"
        and request.table is not None
        and len(request.table.calls) == 1
        and request.table.calls[0].op == "leakage"
        and dataset_info(ctx).get("runner_capabilities") is not None
        and supports(ctx, "leakage")
    )
    if outdated_leakage or (
        result.status == "failed_technical" and result.error != "timeout in poll"
    ):
        # a rerun would find the same failed job: ask the runner once more
        result = ctx.run_job_blocking(request, timeout_seconds=timeout, fresh=True)
    if result.status == "done":
        return result
    if result.status == "not_computed":
        return NotComputedAnswer(result.error)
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
    require_capability(ctx, "profile")
    ask = ProfileAsk(
        options=profile_options(ctx.settings),
        filename=dataset_info(ctx).get("original_filename") or "",
    )
    result = run_job(ctx, _request(ctx, kind="profile", profile=ask))
    if isinstance(result, NotComputedAnswer):
        raise missing_core("profile")
    if result.profile is None:
        raise StepError("RUNNER_FAILED", f"The runner sent no profile of the file. {_START_RUNNER}")
    card = result.profile
    if any("levels_withheld" in v.flags for v in card.variables):
        gaps = [
            "Not computed on the Local Node: text_variants (levels withheld).",
            "Not computed on the Local Node: value_labels (levels withheld).",
            "Not computed on the Local Node: recode (levels withheld).",
        ]
        if any(
            v.type == "numeric" and v.summary.mean is None and v.summary.sd is None
            for v in card.variables
        ):
            gaps.append("Not computed on the Local Node: numeric_summary (quantiles withheld).")
        card.report.gaps = list(dict.fromkeys([*card.report.gaps, *gaps]))
    return card


def table(ctx: RunContext, ask: TableAsk) -> list[dict[str, Any] | NotComputedAnswer]:
    """The answers of the runner to the calls of ``ask``, one per call."""
    result = run_job(ctx, _request(ctx, kind="table", table=ask))
    if isinstance(result, NotComputedAnswer):
        return [result for _ in ask.calls]
    found = result.table
    if found is None or len(found) != len(ask.calls):
        raise StepError("RUNNER_FAILED", f"The runner sent no complete answer. {_START_RUNNER}")
    return found
