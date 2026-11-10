"""In auto nothing waits for a human except the budget: every wait point settles by itself."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from logos_contract import ConsultationResult, FailureInfo
from sqlalchemy import select

from management.core.errors import APIError
from management.research.models import PiConsultation, ResearchRun, StageDecision, StageRun
from management.research.orchestrator import resume_interrupted_runs
from management.research.pi import apply as pi_apply
from management.research.pi import service as pi_service
from management.research.pi.service import PI_ANSWER_TIMEOUT, sweep
from tests.helpers.pi_env import blocked_outcome, blocking, decided, next_outcome, pi_env

pytestmark = pytest.mark.slow

ACCEPT_H1 = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}


async def _fail_latest(env, message="Model call failed"):
    fake = env.fakes["hypothesis"]
    engine_run_id = list(fake.states)[-1]
    await fake.fail(engine_run_id, "llm_error", message)
    return (env.pi.of_kind("failure") or [None])[-1]


async def _run(env):
    async with env.harness.factory() as db:
        return await db.get(ResearchRun, env.run_id)


async def _kinds(env, kind, stage_key="hypothesis"):
    async with env.harness.factory() as db:
        stage_ids = set(
            await db.scalars(select(StageRun.id).where(StageRun.stage_key == stage_key))
        )
    return [c for c in await env.consultations() if c.kind == kind and c.stage_run_id in stage_ids]


# --- a failure belongs to the PI, with a bounded rerun ----------------------------


async def test_auto_failure_is_decided_by_the_pi_and_the_stage_restarts(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        request = await _fail_latest(env)
        assert request.authority == "decide"
        assert [a.action for a in request.allowed] == ["rerun"]
        await env.pi.respond(request, decided(request, {"action": "rerun"}))
        assert (await env.consultation(request)).status == "applied"
        assert len(env.fakes["hypothesis"].requests) == 2
        (decision,) = await env.rows(StageDecision, StageDecision.action == "rerun")
        assert decision.actor == "pi"
        assert (await _run(env)).status == "running"


async def test_auto_third_failure_ends_the_run_with_its_failure_and_asks_nobody(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        for _ in range(pi_service.AUTO_FAILURE_RERUNS):
            request = await _fail_latest(env)
            await env.pi.respond(request, decided(request, {"action": "rerun"}))
        assert len(env.fakes["hypothesis"].requests) == 3
        await _fail_latest(env)
        assert len(env.pi.of_kind("failure")) == 2  # no third question
        run = await _run(env)
        assert run.status == "failed" and run.failure_message == "Model call failed"
        (event,) = [
            e for e in await env.events("decision.recorded") if e.payload["action"] == "end"
        ]
        assert event.actor == "system"
        assert event.payload["reason"] == (
            "stage failed 3 times; the run ends with its failure report"
        )
        open_rows = [
            c for c in await env.consultations() if c.status in {"queued", "sent", "decided"}
        ]
        assert open_rows == []
        assert not [c for c in await env.consultations() if c.status == "awaiting_researcher"]
        (info,) = [
            e
            for e in await env.events("attention.required")
            if e.payload.get("reason") == "failure_bound"
        ]
        assert info.payload["blocking"] is False


async def test_light_failure_is_never_ended_by_the_bound(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        await env.settle_charter()
        for _ in range(pi_service.AUTO_FAILURE_RERUNS + 1):
            request = await _fail_latest(env)
            assert request.authority == "advise"
            assert [a.action for a in request.allowed] == ["rerun", "stop"]
            await env.pi.respond(request, decided(request, {"action": "rerun"}))
            assert (await env.consultation(request)).status == "awaiting_researcher"
            assert (await env.endorse(request)).status_code == 200
        assert len(env.pi.of_kind("failure")) == pi_service.AUTO_FAILURE_RERUNS + 1
        assert await env.events("decision.recorded") != []


async def test_auto_failure_that_the_pi_answers_with_stop_is_rerun_by_the_fallback(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        request = await _fail_latest(env)
        await env.pi.respond(request, decided(request, {"action": "stop"}))
        row = await env.consultation(request)
        assert row.status == "applied" and row.result["escalate"]["reason_code"] == "cannot_decide"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "rerun")
        assert decision.actor == "system" and decision.reason.startswith("auto fallback:")
        assert len(env.fakes["hypothesis"].requests) == 2


# --- an auto escalation or apply error takes the fallback, light hands over -----------


async def test_auto_apply_error_takes_the_fallback_and_the_stage_goes_on(tmp_path, monkeypatch):
    real = pi_apply.apply_decision

    async def apply_once_broken(db, app_state, run, consultation, stage_run, result, **kwargs):
        if kwargs["actor"] == "pi":
            raise APIError(409, "SCHEMA_MISMATCH", "Next engine does not accept it")
        return await real(db, app_state, run, consultation, stage_run, result, **kwargs)

    monkeypatch.setattr(pi_apply, "apply_decision", apply_once_broken)
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(outcome, decided(outcome, ACCEPT_H1))
        row = await env.consultation(outcome)
        assert row.status == "applied"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system"
        assert decision.reason == "auto fallback: applying the PI decision failed: " + (
            "Next engine does not accept it"
        )
        assert len(env.fakes["experiment_design"].requests) == 1


async def test_auto_fallback_that_fails_too_hands_over(tmp_path, monkeypatch):
    async def broken(*args, **kwargs):
        raise APIError(409, "ARTIFACT_NOT_READY", "Published primary artifact is missing")

    monkeypatch.setattr(pi_apply, "apply_decision", broken)
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(outcome, decided(outcome, ACCEPT_H1))
        assert (await env.consultation(outcome)).status == "awaiting_researcher"


# --- the PI call fails -----------------------------------------------------------------


async def test_auto_pi_failing_on_the_outcome_is_retried_then_the_fallback_accepts(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto") as env:
        env.pi.unreachable = True
        await env.settle_charter()
        outcomes = await _kinds(env, "stage_outcome")
        assert [c.status for c in outcomes] == ["failed"]
        assert await env.events("pi.recommendation") == []
        await sweep(env.harness.app.state)  # the retry fails as well
        outcomes = await _kinds(env, "stage_outcome")
        assert sorted(c.status for c in outcomes) == ["applied", "failed"]
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system"
        assert decision.reason == "auto fallback: the PI could not answer (pi_unavailable)"
        assert len(env.fakes["experiment_design"].requests) == 1
        await sweep(env.harness.app.state)  # no third try
        assert len(await _kinds(env, "stage_outcome")) == 2


async def test_auto_pi_answer_refused_at_its_one_step_ends_with_the_stage_accepted_and_the_risk(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        findings = blocking("greeting.text", "F1", "A reader sees no sign the greeting was chosen")
        outcome = await blocked_outcome(env, findings)
        assert outcome.settings.pi_steps_by_kind["stage_outcome"] == 1
        refused = FailureInfo(code="step_limit", message="pi did not call decide within 1 steps")
        for _ in range(2):  # the first answer and the one retry are both refused by the guards
            request = next_outcome(env)
            result = ConsultationResult(
                consultation_id=request.consultation_id, status="failed", failure=refused
            )
            assert (await env.pi.respond(request, result)).status_code == 200
            await sweep(env.harness.app.state)
        outcomes = await _kinds(env, "stage_outcome")
        assert sorted(c.status for c in outcomes) == ["applied", "failed"]
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system"
        assert decision.reason == "auto fallback: the PI could not answer (pi_failed)"
        (applied,) = [c for c in outcomes if c.status == "applied"]
        assert "F1: A reader sees no sign the greeting was chosen" in applied.result["handoff"][1]
        run = await _run(env)
        assert run.status == "running"
        (item,) = run.obligations
        assert (item["finding_id"], item["status"]) == ("F1", "open")
        assert item["target_stage_key"] == "experiment_design"
        assert len(env.fakes["experiment_design"].requests) == 1


async def test_auto_pi_failing_once_on_the_outcome_is_retried_and_decides(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        env.pi.unreachable = True
        env.pi.unreachable = False
        await sweep(env.harness.app.state)
        retried = env.pi.of_kind("stage_outcome")[-1]
        await env.pi.respond(retried, decided(retried, ACCEPT_H1))
        assert (await env.consultation(retried)).status == "applied"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "pi"


async def test_auto_pi_failing_on_a_failure_consultation_reruns_it(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        env.pi.unreachable = True
        await _fail_latest(env)
        await sweep(env.harness.app.state)
        failures = await _kinds(env, "failure")
        assert sorted(c.status for c in failures) == ["applied", "failed"]
        (decision,) = await env.rows(StageDecision, StageDecision.action == "rerun")
        assert decision.actor == "system"
        assert len(env.fakes["hypothesis"].requests) == 2


async def test_light_pi_failing_on_the_outcome_waits_for_the_researcher(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        env.pi.unreachable = True
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        await sweep(env.harness.app.state)
        outcomes = await _kinds(env, "stage_outcome")
        assert [c.status for c in outcomes] == ["failed"]
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert "pi_failed" in reasons
        assert await env.rows(StageDecision, StageDecision.action == "accept") == []


# --- a consultation stuck in sent -------------------------------------------------------


async def _age(env, request, minutes):
    async with env.harness.factory() as db:
        row = await db.get(PiConsultation, UUID(request.consultation_id))
        row.created_at = datetime.now(UTC) - timedelta(minutes=minutes)
        await db.commit()


async def test_auto_sweep_asks_again_for_an_outcome_stuck_in_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        assert (await env.consultation(outcome)).status == "sent"
        await _age(env, outcome, PI_ANSWER_TIMEOUT.total_seconds() / 60 + 1)
        await sweep(env.harness.app.state)
        old = await env.consultation(outcome)
        assert old.status == "failed" and old.failure["code"] == "pi_timeout"
        rows = {c.status for c in await _kinds(env, "stage_outcome")}
        assert rows == {"failed", "sent"}
        assert len(env.pi.of_kind("stage_outcome")) == 2


async def test_light_sweep_leaves_a_charter_stuck_in_sent_to_the_researcher(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        await _age(env, request, PI_ANSWER_TIMEOUT.total_seconds() / 60 + 1)
        await sweep(env.harness.app.state)
        assert (await env.consultation(request)).status == "sent"


# --- the engine was unreachable when the stage started ----------------------------------


@pytest.mark.parametrize("mode", ["auto", "light"])
async def test_sweep_starts_a_stage_the_engine_could_not_be_reached_for(tmp_path, mode):
    async with pi_env(tmp_path, mode, scripted=False) as env:
        fake = env.fakes["hypothesis"]
        fake.set_unreachable(True)
        await env.settle_charter()
        async with env.harness.factory() as db:
            (stage,) = (await db.scalars(select(StageRun))).all()
        assert stage.status == "PENDING" and stage.engine_run_id is None
        since = stage.engine_unreachable_since
        assert since is not None
        await sweep(env.harness.app.state)  # still down: stays pending, keeps its first time
        async with env.harness.factory() as db:
            stage = await db.get(StageRun, stage.id)
        assert stage.status == "PENDING" and stage.engine_unreachable_since == since
        fake.set_unreachable(False)
        await sweep(env.harness.app.state)
        async with env.harness.factory() as db:
            (stage,) = (await db.scalars(select(StageRun))).all()
        assert stage.status == "RUNNING" and stage.engine_run_id is not None
        assert len(fake.requests) == 1
        assert (await _run(env)).status == "running"
        await sweep(env.harness.app.state)  # nothing left to restart
        assert len(fake.requests) == 1


# --- the resume after an engine restart did not reach the engine ------------------------


@pytest.mark.parametrize("mode", ["auto", "light"])
async def test_sweep_resumes_a_run_the_interrupted_resume_missed(tmp_path, mode):
    async with pi_env(tmp_path, mode, scripted=False) as env:
        fake = env.fakes["hypothesis"]
        await env.settle_charter()
        (engine_run_id,) = fake.states
        fake.set_unreachable(True)
        await fake.interrupt(engine_run_id)
        assert fake.resumes == [] and (await _run(env)).status == "paused"
        fake.set_unreachable(False)
        await sweep(env.harness.app.state)
        assert len(fake.resumes) == 1
        assert fake.states[engine_run_id].phase == "drafting"
        assert (await _run(env)).status == "running"


async def test_sweep_does_not_resume_a_pause_the_researcher_asked_for(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        fake = env.fakes["hypothesis"]
        await env.settle_charter()
        (engine_run_id,) = fake.states
        assert (await env.post("/pause")).status_code == 200
        await resume_interrupted_runs(env.harness.app.state)
        await sweep(env.harness.app.state)
        assert fake.resumes == []
        assert (await _run(env)).status == "paused"
        await fake.interrupt(
            engine_run_id
        )  # an engine restart after the pause: still the researcher's
        await sweep(env.harness.app.state)
        assert fake.resumes == []


async def test_auto_charter_escalation_skips_the_charter_and_starts_the_first_stage(tmp_path):
    from tests.helpers.pi_env import CHARTER

    async with pi_env(tmp_path, "auto") as env:
        request = env.pi.of_kind("charter")[0]
        await env.pi.respond(
            request,
            decided(
                request,
                {"action": "charter", "charter": CHARTER},
                escalate={"reason_code": "cannot_decide", "message": "No clear question"},
            ),
        )
        assert (await env.consultation(request)).status == "applied"
        assert (await _run(env)).charter_status == "skipped"
        assert len(env.fakes["hypothesis"].requests) == 1
