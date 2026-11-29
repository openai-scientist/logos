"""The deterministic graders. A grader reads the outcome (and the task's planted truth) and
returns one check; none of them calls a model."""

from __future__ import annotations

from logos_eval.suite import tasks as task_module
from logos_eval.suite.graders import integrity, stages, truth
from logos_eval.suite.graders.base import FAIL, NA, PARTIAL, PASS, Check, Context, Grader
from logos_eval.suite.graders.questions import erp_questions
from logos_eval.suite.graders.reconcile import reconcile
from logos_eval.suite.graders.strobe import strobe_coverage
from logos_eval.suite.outcome import Outcome
from logos_eval.suite.tasks import Task

REGISTRY: dict[str, Grader] = {
    **truth.GRADERS,
    **integrity.GRADERS,
    **stages.GRADERS,
    "erp_questions": erp_questions,
    "strobe_coverage": strobe_coverage,
    "reconcile": reconcile,
}

__all__ = ["FAIL", "NA", "PASS", "REGISTRY", "Check", "Context", "context", "grade"]


def context(outcome: Outcome, task: Task | None) -> Context:
    """The grading context of a trial: the task's truth and table are rebuilt from its seed."""
    if task is None or task.datasets[0].path is not None:
        return Context(outcome, task)
    frame, planted = task_module.build(task, seed=outcome.aux.get("data_seed"))
    return Context(outcome, task, planted, frame)


def grade(outcome: Outcome, task: Task | None, only: tuple[str, ...] | None = None) -> list[Check]:
    """Every grader the task lists plus the generic ones. With no task, the generic ones that
    need no planted value."""
    names = (*task_module.GENERIC, *(task.graders if task else ())) if only is None else only
    ctx = context(outcome, task)
    return [_run(name, ctx) for name in dict.fromkeys(names)]


def _run(name: str, ctx: Context) -> Check:
    """One grader; a grader that breaks on one trial leaves that check unjudged, not the run."""
    try:
        return REGISTRY[name](ctx)
    except Exception as error:  # noqa: BLE001
        return Check(name, PARTIAL, f"grader error: {type(error).__name__}: {error}"[:300])
