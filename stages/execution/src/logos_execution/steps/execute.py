"""``execute``: run the job on the runner, trying again after a technical failure.

Each attempt is a new job. The attempts and the last result are kept in ``execute.json``. After
the last failed attempt the stage goes on without a result and records the gap.
"""

from __future__ import annotations

from logos_contract import JobRequest, JobResult
from logos_engine import RunContext, StepResult

from logos_execution.steps import prepare

STEP = "execute"
EXECUTE = "execute.json"


async def run(ctx: RunContext) -> StepResult:
    if not ctx.read_json(prepare.STEP, prepare.PREPARE)["sealed"]:
        return StepResult(outputs={EXECUTE: {"attempts": 0, "result": None, "gaps": []}})
    request = JobRequest.model_validate(ctx.read_json(prepare.STEP, prepare.REQUEST))
    settings = ctx.settings
    wait_seconds = settings.job_timeout_seconds + settings.job_wait_margin_seconds
    result: JobResult | None = None
    attempts = 0
    while attempts < settings.job_attempts:
        result = await ctx.run_job(
            request, timeout_seconds=wait_seconds, fresh=attempts > 0
        )
        attempts += 1
        ctx.emit(
            "execution.job_attempt",
            {"attempt": attempts, "status": result.status, "error": result.error},
            f"Job attempt {attempts}: {result.status}",
        )
        if result.status != "failed_technical":
            break
    assert result is not None
    gaps: list[str] = []
    if result.status == "failed_technical":
        result_json = None
        gaps.append(
            f"execute: the job failed after {attempts} attempt(s)"
            + (f" ({result.error})" if result.error else "")
        )
    else:
        result_json = result.model_dump(mode="json", by_alias=True)
        if result.status == "snapshot_changed":
            gaps.append("execute: the data file differs from the sealed snapshot")
    return StepResult(
        outputs={EXECUTE: {"attempts": attempts, "result": result_json, "gaps": gaps}}, gaps=gaps
    )
