from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from logos_contract import (
    AllowedAction,
    Charter,
    ConsultationResult,
    EvidencePoint,
    PIDecision,
)

from management.research.pi import apply as pi_apply

pytestmark = pytest.mark.unit


def _result(action, **decision_fields):
    decision = PIDecision(action=action, **decision_fields)
    return ConsultationResult(
        consultation_id="consultation",
        status="decided",
        decision=decision,
        rationale="The evidence supports this next step.",
        brief="The PI's recommendation",
        evidence=[EvidencePoint(ref="record-1", point="The stage found a gap")],
        handoff=["H1 needs review"],
    )


def test_proposal_words_explain_the_action_in_both_languages_and_warn_about_a_lock():
    send_back = _result("send_back", target_stage_key="experiment_design")
    english = pi_apply.proposal_words("en", send_back, locked=True)
    assert "go back to experiment design" in english
    assert "The research assistant proposes" in english
    assert "drops the lock" in english
    assert "record-1" not in english

    explore = _result("explore", question="Which subgroup needs another look?")
    vietnamese = pi_apply.proposal_words("vi", explore)
    assert "hỏi thêm dữ liệu: Which subgroup needs another look?" in vietnamese
    assert "Dựa trên: The stage found a gap." in vietnamese


def test_token_and_risk_matching_treat_ids_as_whole_tokens():
    assert pi_apply._token("F1-1").search("risk F1-1 is open")
    assert not pi_apply._token("F1-1").search("risk F1-10 is open")
    assert pi_apply._risk_stated(["H1: F1-1 is a known risk"], "H1", {"F1-1"})
    assert not pi_apply._risk_stated(["H10: F1-1 is a known risk"], "H1", {"F1-1"})


@pytest.mark.asyncio
async def test_current_consultation_checks_the_kind_and_still_current_stage():
    class Db:
        def __init__(self, scalar_value=None):
            self.scalar_value = scalar_value

        async def scalar(self, _query):
            return self.scalar_value

    inactive = SimpleNamespace(status="completed")
    consultation = SimpleNamespace(kind="stage_outcome")
    assert not await pi_apply.is_current(
        Db(), inactive, consultation, SimpleNamespace(status="COMPLETED")
    )

    run = SimpleNamespace(status="running", charter_status="pending", iteration=2)
    assert await pi_apply.is_current(Db(), run, SimpleNamespace(kind="charter"), None)
    run.charter_status = "settled"
    assert not await pi_apply.is_current(Db(), run, SimpleNamespace(kind="charter"), None)
    assert not await pi_apply.is_current(Db(), run, SimpleNamespace(kind="stage_outcome"), None)
    assert await pi_apply.is_current(
        Db(), run, SimpleNamespace(kind="stage_outcome"), SimpleNamespace(status="COMPLETED")
    )
    failed_stage = SimpleNamespace(status="FAILED", iteration=2, research_run_id="run", id="stage")
    assert await pi_apply.is_current(Db(), run, SimpleNamespace(kind="failure"), failed_stage)
    assert not await pi_apply.is_current(
        Db("prior"), run, SimpleNamespace(kind="failure"), failed_stage
    )
    assert await pi_apply.is_current(
        Db(), SimpleNamespace(status="completed"), SimpleNamespace(kind="close"), SimpleNamespace()
    )


@pytest.mark.asyncio
async def test_decision_guard_rejects_unlisted_actions_and_unavailable_exploration():
    consultation = SimpleNamespace(request={"allowed": []}, kind="stage_outcome")
    result = _result("accept")
    refused = await pi_apply.check_decision(None, None, consultation, None, result)
    assert refused.reason_code == "cannot_decide"
    assert "not allowed" in refused.message

    consultation = SimpleNamespace(
        request={"allowed": [AllowedAction(action="explore").model_dump(mode="json")]},
        kind="stage_outcome",
    )
    result = _result("explore", question="What should be explored?")
    refused = await pi_apply.check_decision(
        None,
        SimpleNamespace(settings=SimpleNamespace(explorer_url=None)),
        consultation,
        None,
        result,
    )
    assert refused.reason_code == "cannot_decide"
    assert "not available" in refused.message


@pytest.mark.asyncio
async def test_fallback_accept_removes_blocked_hypotheses_but_keeps_a_valid_selection(monkeypatch):
    finding = SimpleNamespace(
        severity="blocking",
        finding_id="F1-1",
        issue="The hypothesis lacks a falsification criterion",
        anchor=SimpleNamespace(locator="item:H1"),
    )

    async def review(_db, _app_state, _stage_run):
        return SimpleNamespace(findings=[finding])

    monkeypatch.setattr(pi_apply, "latest_review", review)
    stage_run = SimpleNamespace(
        config_snapshot={"selection": {"key": "hypothesis_ids", "valid_ids": ["H1", "H2"]}}
    )
    decision, handoff = await pi_apply._fallback_accept(None, None, stage_run, "the PI timed out")
    assert decision.action == "accept"
    assert decision.selection == {"hypothesis_ids": ["H2"]}
    assert handoff[0] == "Auto fallback accepted this stage: the PI timed out"
    assert "F1-1" in handoff[1]


@pytest.mark.asyncio
async def test_fallback_result_reruns_failures_reports_closes_and_preserves_pi_context(monkeypatch):
    consultation = SimpleNamespace(kind="failure", id="failure-consultation")
    stage = SimpleNamespace(stage_key="hypothesis")

    async def no_failures(_db, _stage):
        return 0

    monkeypatch.setattr(pi_apply, "failed_stage_runs", no_failures)
    fallback = await pi_apply._fallback_result(None, None, consultation, stage, "timeout", None)
    assert fallback.decision.action == "rerun"
    assert fallback.rationale == "auto fallback: timeout"

    async def too_many_failures(_db, _stage):
        return 99

    monkeypatch.setattr(pi_apply, "failed_stage_runs", too_many_failures)
    assert await pi_apply._fallback_result(None, None, consultation, stage, "timeout", None) is None

    close = SimpleNamespace(kind="close", id="close-consultation")
    report = await pi_apply._fallback_result(None, None, close, None, "no answer", None)
    assert report.decision.action == "report"

    outcome = SimpleNamespace(kind="stage_outcome", id="outcome-consultation")
    outcome_stage = SimpleNamespace(
        config_snapshot={"selection": {"key": "hypothesis_ids", "valid_ids": ["H1", "H2"]}}
    )

    async def no_review(_db, _app_state, _stage):
        return None

    monkeypatch.setattr(pi_apply, "latest_review", no_review)
    original = _result("send_back", target_stage_key="hypothesis")
    combined = await pi_apply._fallback_result(
        None, None, outcome, outcome_stage, "review failed", original
    )
    assert combined.decision.action == "accept"
    assert combined.handoff[-1] == "H1 needs review"


def test_charter_questions_and_stuck_consultations_are_detected():
    charter = Charter(
        objectives=["Answer the question"],
        success_criteria=["A useful answer"],
        open_questions=["Which outcome matters?"],
    )
    result = _result("charter", charter=charter)
    assert pi_apply._questions_of(SimpleNamespace(kind="charter"), result) == [
        "Which outcome matters?"
    ]
    assert pi_apply._questions_of(SimpleNamespace(kind="close"), result) == []

    old = datetime.now(UTC) - timedelta(minutes=11)
    assert pi_apply._stuck(SimpleNamespace(status="sent", sent_at=old, created_at=old, result=None))
    assert not pi_apply._stuck(
        SimpleNamespace(status="applied", sent_at=old, created_at=old, result=None)
    )
    assert not pi_apply._stuck(
        SimpleNamespace(status="queued", sent_at=None, created_at=None, result=None)
    )
    assert pi_apply._dump(result)["decision"]["action"] == "charter"


def test_auto_charter_questions_become_explicit_assumptions(monkeypatch):
    charter = Charter(
        objectives=["Answer the question"],
        success_criteria=["A useful answer"],
        open_questions=["Which outcome matters?"],
    )
    result = _result("charter", charter=charter)
    events = []
    monkeypatch.setattr(pi_apply, "append_run_event", lambda *args, **kwargs: events.append(args))
    updated = pi_apply._close_open_questions(
        SimpleNamespace(interaction_mode="auto"),
        SimpleNamespace(id="run", interaction_mode="auto"),
        SimpleNamespace(kind="charter", id="consultation"),
        result,
    )
    assert updated.decision.charter.open_questions == []
    assert updated.decision.charter.assumptions == ["Unasked: Which outcome matters?"]
    assert events
