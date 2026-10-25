"""``publish``: write ``run.json`` and ``results.md``."""

from __future__ import annotations

from logos_contract.artifacts.dataset import SurveyDesign
from logos_contract.artifacts.execution import ExecutionRun, JudgedRow
from logos_engine import RunContext, StepResult

from logos_execution import results
from logos_execution.steps import execute, judge, prepare

STEP = "publish"
RUN = "run.json"
RESULTS = "results.md"


def run(ctx: RunContext) -> StepResult:
    prepared = ctx.read_json(prepare.STEP, prepare.PREPARE)
    executed = ctx.read_json(execute.STEP, execute.EXECUTE)
    judged = ctx.read_json(judge.STEP, judge.JUDGED)
    design = SurveyDesign.model_validate(prepared["design"]) if prepared.get("design") else None
    execution = ExecutionRun(
        seal_id=prepared.get("seal_id", ""),
        spec_sha256=prepared.get("spec_sha256", ""),
        confirmatory=prepared.get("confirmatory", False),
        sampling="survey" if design else "simple_random",
        rows=[JudgedRow.model_validate(r) for r in judged["rows"]],
        attempts=executed["attempts"],
        gaps=[*prepared["gaps"], *executed["gaps"], *judged["gaps"]],
    )
    return StepResult(
        outputs={
            RUN: execution.model_dump(mode="json", by_alias=True),
            RESULTS: results.render(execution, design),
        }
    )
