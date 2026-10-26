"""``publish``: write ``run.json``, ``records.json`` and ``results.md``."""

from __future__ import annotations

from logos_contract import Calibration, EvidenceRecords, JobRequest
from logos_contract.artifacts.dataset import SurveyDesign
from logos_contract.artifacts.execution import ExecutionRun, JudgedRow
from logos_engine import RunContext, StepResult

from logos_execution import inputs, records, results
from logos_execution.steps import code, execute, judge, prepare

STEP = "publish"
RUN = "run.json"
RECORDS = "records.json"
RESULTS = "results.md"


def run(ctx: RunContext) -> StepResult:
    prepared = ctx.read_json(prepare.STEP, prepare.PREPARE)
    executed = ctx.read_json(execute.STEP, execute.EXECUTE)
    judged = ctx.read_json(judge.STEP, judge.JUDGED)
    coded = code.saved_rows(ctx)
    design = SurveyDesign.model_validate(prepared["design"]) if prepared.get("design") else None
    execution = ExecutionRun(
        seal_id=prepared.get("seal_id", ""),
        spec_sha256=prepared.get("spec_sha256", ""),
        confirmatory=prepared.get("confirmatory", False),
        sampling="survey" if design else "simple_random",
        rows=[JudgedRow.model_validate(r) for r in judged["rows"]],
        attempts=executed["attempts"],
        gaps=[*prepared["gaps"], *_code_gaps(ctx), *executed["gaps"], *judged["gaps"]],
    )
    shas = {r["experiment_id"]: r["sha256"] for r in coded if r["status"] == "sealed"}
    evidence = _records(ctx, prepared, executed, execution, shas)
    calibrations = [Calibration.model_validate(r["calibration"]) for r in coded if r["calibration"]]
    grades = {r.analysis_id: r.grade for r in evidence.records}
    return StepResult(
        outputs={
            RUN: execution.model_dump(mode="json", by_alias=True),
            RECORDS: evidence.model_dump(mode="json", by_alias=True),
            RESULTS: results.render(execution, design, grades, calibrations),
        }
    )


def _code_gaps(ctx: RunContext) -> list[str]:
    return ctx.read_json(code.STEP, code.CODE)["gaps"] if ctx.exists(code.STEP, code.CODE) else []


def _records(
    ctx: RunContext, prepared: dict, executed: dict, execution: ExecutionRun, shas: dict[str, str]
):
    if not prepared["sealed"]:
        return EvidenceRecords(engine_run_id=ctx.run_id)
    request = JobRequest.model_validate(ctx.read_json(prepare.STEP, prepare.REQUEST))
    saved = executed["result"]
    return records.build(
        ctx.run_id,
        execution,
        inputs.parse_index(inputs.read_index_bytes(ctx)).experiments,
        inputs.read_hypotheses(ctx).hypotheses,
        executed.get("history", []),  # an execute step saved before attempts were kept
        request.snapshot_sha256,
        saved["runner_version"] if saved else None,
        ctx.request.round,
        shas,
    )
