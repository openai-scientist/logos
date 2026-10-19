"""Run a step body in the run's workspace; a workflow error ends the science early (R1)."""

from collections.abc import Callable

from logos_engine import RunContext, StepResult

from logos_experiment_design.contracts import WorkflowError
from logos_experiment_design.workspace import Run, Workspaces


def guarded(
    spaces: Workspaces,
    ctx: RunContext,
    body: Callable[[Run], StepResult],
    *,
    create: bool = False,
) -> StepResult:
    run = spaces.open(ctx, create=create)
    with run.store.execution():
        try:
            return body(run)
        except WorkflowError as exc:
            return run.stop(str(exc))
