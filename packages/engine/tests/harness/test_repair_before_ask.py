"""A confirmed blocking finding goes back to the agent while a review round is left; the refusal
is not the researcher's, and with no round left the finding stays a known risk."""

from logos_contract.base import Severity

from logos_engine.harness import (
    Actor,
    HarnessFinding,
    Reviewer,
)
from logos_engine.harness.actions import NOT_APPROVED
from logos_engine.harness.review import return_blocking, review_before, reviewed_record

from .toy_engine import (
    _verify,
)


def _blocking() -> HarnessFinding:
    return HarnessFinding(
        category="logic",
        severity=Severity.blocking,
        anchor="plan.steps",
        evidence="quote of plan.steps",
        failure_scenario="plan.steps is wrong",
        fix="repair plan.steps",
    )


def _reviewer(*findings: HarnessFinding) -> Reviewer:
    async def review(ctx, obj):
        return list(findings)

    return Reviewer("r", frozenset({"logic"}), review, _verify)


async def test_the_refusal_names_the_finding_and_is_not_counted_as_the_researchers(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, [_reviewer(_blocking())], 2)
    words = return_blocking(ws, "plan", 2)
    assert "repair plan.steps" in words and not words.startswith(NOT_APPROVED)
    assert reviewed_record(ws, "plan")["returned"] is True
    assert return_blocking(ws, "plan", 2) == ""


async def test_with_no_round_left_the_finding_stays_a_known_risk_and_is_not_sent_back(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, [_reviewer(_blocking())], 1)
    assert return_blocking(ws, "plan", 1) == ""
    assert reviewed_record(ws, "plan")["known_risks"]
