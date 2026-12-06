"""The run's research case, read from ``inputs.params.case``.

The dataset stage can start from a topic and a table. The hypothesis stage forms the question.
"""

from __future__ import annotations

from typing import Any

from logos_contract.case import ResearchCase
from logos_engine import RunContext, StepError
from logos_engine.harness import Workspace, earlier_answers_of, same_question, where_answered

#: The topic of the researcher's answer that fixes the outcome column of their own question.
OUTCOME_TOPIC = "outcome"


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


def earlier_outcome(ctx: RunContext, objective: str | None) -> dict[str, Any] | None:
    """The outcome column the researcher approved for this same question on this same file,
    earlier in this run or in an earlier run, with where they did; None without one, or when the
    question is not the same. A run that looks for its own question in the data has none."""
    if objective is None:
        return None
    found = earlier_answers_of(ctx, OUTCOME_TOPIC).get(OUTCOME_TOPIC)
    if found is None or not same_question(found.question, objective):
        return None
    return {
        "column": found.word,
        "where": where_answered(ctx, found),
        "run_id": found.run_id,
        "record_id": found.record_id,
    }


def earlier_outcome_of(ws: Workspace) -> dict[str, Any] | None:
    """The outcome the researcher approved earlier for this question on this file, as the prelude
    found it (``earlier_outcome``)."""
    intent = ws.get("intent") or {}
    working = (ws.get("question_reading") or {}).get("question")
    if working and not same_question(working, intent.get("objective") or ""):
        return None
    return intent.get("earlier_outcome")
