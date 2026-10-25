"""The run's research case, read from ``inputs.params.case``.

The dataset stage runs while the case is still a draft: the problem may be missing, because the
questions this stage proposes become the problem.
"""

from __future__ import annotations

from logos_contract.case import IntentKind, ResearchCase
from logos_engine import RunContext, StepError


def read_case(ctx: RunContext) -> ResearchCase:
    """The draft case of this run; a missing or invalid case fails the step."""
    try:
        return ResearchCase.from_params(ctx.params, settled=False)
    except ValueError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from exc


def objective_of(case: ResearchCase) -> str | None:
    """The researcher's own problem text; None when the researcher gave none.

    A dataset_proposed problem comes from an earlier run of this stage, not the researcher.
    """
    if case.problem is None or case.problem.source != "researcher":
        return None
    return case.problem.text.strip() or None


def is_exploring(ctx: RunContext) -> bool:
    """True when the run asks which questions the dataset can answer; only then are there
    questions to choose from and a brief to write."""
    return read_case(ctx).intent.kind == IntentKind.explore_dataset
