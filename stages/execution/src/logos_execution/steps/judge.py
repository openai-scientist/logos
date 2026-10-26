"""``judge``: apply the verdict rules to the runner's rows."""

from __future__ import annotations

from logos_contract import JobResult
from logos_engine import RunContext, StepResult

from logos_execution import inputs, judge_rules
from logos_execution.steps import code, execute, prepare

STEP = "judge"
JUDGED = "judged.json"


def run(ctx: RunContext) -> StepResult:
    prepared = ctx.read_json(prepare.STEP, prepare.PREPARE)
    if not prepared["sealed"]:
        return StepResult(outputs={JUDGED: {"rows": [], "gaps": []}})
    index = inputs.parse_index(inputs.read_index_bytes(ctx))
    hypotheses = inputs.read_hypotheses(ctx).hypotheses
    saved = ctx.read_json(execute.STEP, execute.EXECUTE)["result"]
    job = JobResult.model_validate(saved) if saved else None
    rows = job.rows if job else []
    sealed_mask = prepared.get("split_mask_sha256")
    split_mismatch = bool(
        job and sealed_mask and job.split_mask_sha256 and job.split_mask_sha256 != sealed_mask
    )
    settings = ctx.settings
    unsealed = code.unsealed_reasons(code.saved_rows(ctx))
    judged = judge_rules.judge_all(
        index.experiments,
        hypotheses,
        rows,
        settings.negative_control_max_share,
        settings.negative_control_k,
        split_mismatch,
        unsealed,
    )
    gaps = []
    if split_mismatch:
        gaps.append("judge: the runner's split differs from the sealed split; no row is tested")
    gaps += judge_rules.incomplete_control_gaps(judged, settings.negative_control_k)
    gaps += [
        f"judge: {e.experiment_id} names no hypothesis of the run, so it is not tested"
        for e in index.experiments
        if (e.family is not None or judge_rules.is_agent_row(e))
        and judge_rules.hypothesis_for(e, hypotheses) is None
    ]
    return StepResult(
        outputs={
            JUDGED: {
                "rows": [r.model_dump(mode="json", by_alias=True) for r in judged],
                "gaps": gaps,
            }
        },
        gaps=gaps,
    )
