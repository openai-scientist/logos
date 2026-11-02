"""The AI PI in the Platform: charter, routing by authority, applying, overriding."""

from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from logos_contract import TokenUsage
from sqlalchemy import select

from management.research.models import (
    PiConsultation,
    PiNote,
    ProjectRecord,
    ResearchRun,
    StageDecision,
    StageRun,
)
from management.research.pi import service as pi_service
from management.research.pi.apply import _risk_stated, check_decision
from management.research.pi.context import allowed_actions, same_stage_send_backs
from management.research.pi.guidance import build_guidance
from management.research.pi.service import add_note, flush_consultations, request_consultation
from tests.helpers.identity import login
from tests.helpers.pi_env import (
    CHARTER,
    blocked_outcome,
    blocking,
    decided,
    next_outcome,
    pi_env,
)
from tests.helpers.projects import PROJECTS

pytestmark = pytest.mark.slow


async def test_consultation_carries_the_oversight_settings_from_platform_settings(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        settings = env.pi.of_kind("charter")[0].settings
        assert settings.llm_timeout_seconds == 180 and settings.contact_email is None
        assert settings.evalue_alpha == 0.05


async def test_consultation_carries_an_admin_edited_ledger_level(tmp_path):
    async with pi_env(tmp_path, "auto", oversight_evalue_alpha=0.1) as env:
        assert env.pi.of_kind("charter")[0].settings.evalue_alpha == 0.1


async def test_charter_auto_starts_first_stage(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        request = env.pi.of_kind("charter")[0]
        assert request.authority == "decide" and request.charter is None
        assert env.fakes["hypothesis"].requests == []
        assert env.run["current_stage"] is None
        await env.settle_charter()
        sent = env.fakes["hypothesis"].requests[0]
        assert sent.interaction_mode == "auto"
        # The charter reaches the stage inside the case, not as guidance lines.
        case = sent.inputs.params["case"]
        assert case["status"] == "settled" and case["charter"]["objectives"] == ["Compare A and B"]
        assert case["charter"]["success_criteria"] == ["A wins by 3 points"]
        assert "guidance" not in sent.inputs.params
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
        assert run.charter_status == "settled"
        assert run.research_case == case
        assert run.research_case["version"] == 2  # the draft was v1; the charter settled it
        review = env.pi.of_kind("stage_outcome")[0]
        assert review.charter.objectives == CHARTER["objectives"]
        assert review.case.status == "settled" and review.case.problem.text == (
            "Compare two retrieval methods"
        )
        (settled,) = await env.events("pi.charter_settled")
        assert settled.payload == {
            "version": 2,
            "author": "pi",
            "consultation_id": request.consultation_id,
        }
        assert "post_hoc" not in settled.payload


async def test_charter_light_waits_for_researcher_then_endorse(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        assert request.authority == "advise"
        assert len(await env.events("attention.required")) == 1
        response = await env.pi.respond(
            request, decided(request, {"action": "charter", "charter": CHARTER})
        )
        assert response.status_code == 200
        (row,) = await env.consultations()
        assert row.status == "awaiting_researcher"
        assert env.fakes["hypothesis"].requests == []
        assert len(await env.events("pi.recommendation")) == 1
        assert (await env.endorse(request)).status_code == 200
        (row,) = [c for c in await env.consultations() if c.kind == "charter"]
        assert row.status == "endorsed"
        assert len(env.fakes["hypothesis"].requests) == 1
        state = (await env.client.get(env.url("/pi"))).json()["data"]
        assert state["charter_status"] == "settled"
        assert state["charter"]["objectives"] == CHARTER["objectives"]
        assert "question" not in state["charter"] and "author" not in state["charter"]


async def test_researcher_writes_charter_instead(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        response = await env.client.put(
            env.url("/pi/charter"),
            json={"charter": CHARTER, "reason": "My own question"},
            headers=env.csrf(),
        )
        assert response.status_code == 200, response.text
        (row,) = [c for c in await env.consultations() if c.kind == "charter"]
        assert row.status == "overridden"
        assert len(env.fakes["hypothesis"].requests) == 1
        # A late answer from the PI changes nothing.
        late = await env.pi.respond(
            request,
            decided(request, {"action": "charter", "charter": CHARTER | {"objectives": ["Other"]}}),
        )
        assert late.status_code == 200
        async with env.harness.factory() as db:
            case = (await db.get(ResearchRun, env.run_id)).research_case
        assert case["charter"]["objectives"] == CHARTER["objectives"]
        assert case["status"] == "settled"
        # The author and the reason are in the notebook, not in the case.
        notes = await env.rows(PiNote, PiNote.kind == "decision")
        assert any("settled by researcher" in n.text and "My own question" in n.text for n in notes)
        assert "author" not in case["charter"] and "reason" not in case["charter"]


async def test_an_auto_stage_opens_no_gate_and_goes_to_the_stage_outcome(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        assert env.fakes["hypothesis"].requests[0].interaction_mode == "auto"
        assert (await env.current())["status"] == "COMPLETED"
        assert [c.kind for c in await env.consultations()] == ["charter", "stage_outcome"]
        assert env.fakes["hypothesis"]._answers == {}  # nobody answered a gate: none was opened
        assert await env.rows(StageDecision, StageDecision.action == "approve") == []
        outcome = next_outcome(env)
        assert outcome.authority == "decide"
        assert outcome.models.lead.model == "review"


async def test_light_gate_goes_to_the_researcher_without_a_consultation(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        stage = await env.current()
        assert stage["status"] == "RUNNING" and stage["open_gate"] is not None
        assert [c.kind for c in await env.consultations()] == ["charter"]
        events = await env.events("attention.required")
        assert events[-1].payload["gate_id"] == stage["open_gate"]["gate_id"]
        response = await env.gate(stage, action="approve")
        assert response.status_code == 200, response.text
        assert (await env.current())["status"] == "COMPLETED"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "approve")
        assert decision.actor == "user" and decision.decided_by_user_id is not None
        assert env.pi.of_kind("stage_outcome")[0].authority == "advise"


async def test_question_gate_in_light_goes_to_the_researcher(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        await env.settle_charter()
        fake = env.fakes["hypothesis"]
        (engine_run_id,) = fake.states
        before = len(await env.events("attention.required"))
        await fake.open_question_gate(
            engine_run_id, step_key="topic", options=["narrow", "broad"], default="narrow"
        )
        stage = await env.current()
        assert stage["open_gate"]["kind"] == "question"
        assert len(await env.events("attention.required")) == before + 1
        assert [c.kind for c in await env.consultations()] == ["charter"]
        assert (await env.gate(stage, action="answer", option_id="broad")).status_code == 200


async def test_attention_is_raised_in_auto_for_a_gate_the_rule_does_not_own(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        fake = env.fakes["hypothesis"]
        (engine_run_id,) = fake.states
        request = fake._requests[engine_run_id]
        fake._requests[engine_run_id] = request.model_copy(update={"interaction_mode": "light"})
        await fake.open_question_gate(
            engine_run_id, step_key="topic", options=["narrow", "broad"], default="narrow"
        )
        events = await env.events("attention.required")
        assert events[-1].payload["gate_id"] == (await env.current())["open_gate"]["gate_id"]


async def test_light_pi_action_that_is_not_allowed_at_the_outcome_hands_over(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        outcome = next_outcome(env)
        await env.pi.respond(outcome, decided(outcome, {"action": "rerun"}))
        row = await env.consultation(outcome)
        assert row.status == "awaiting_researcher"
        assert row.result["escalate"]["reason_code"] == "cannot_decide"


async def test_auto_pi_action_that_is_not_allowed_at_the_outcome_takes_the_fallback(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(outcome, decided(outcome, {"action": "rerun"}))
        row = await env.consultation(outcome)
        assert row.status == "applied"
        assert row.result["escalate"]["reason_code"] == "cannot_decide"
        assert row.result["rationale"].startswith("auto fallback: cannot_decide:")
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system" and decision.reason.startswith("auto fallback:")
        assert decision.payload["consultation_id"] == outcome.consultation_id
        assert len(env.fakes["experiment_design"].requests) == 1
        assert await env.rows(PiConsultation, PiConsultation.status == "awaiting_researcher") == []


async def test_stage_outcome_accept_by_pi_passes_handoff_note(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        assert outcome.authority == "decide"
        accept = next(a for a in outcome.allowed if a.action == "accept")
        assert accept.selection_key == "hypothesis_ids"
        primary = next(a for a in outcome.artifacts if a.role == "primary")
        assert primary.stage_run_id == outcome.situation.stage_run_id
        response = await env.pi.respond(
            outcome,
            decided(
                outcome,
                {
                    "action": "accept",
                    "selection": {"hypothesis_ids": ["H1"]},
                    "note": "Focus on H1",
                },
                handoff=["Check the baselines first"],
            ),
        )
        assert response.status_code == 200, response.text
        sent = env.fakes["experiment_design"].requests[0]
        assert sent.inputs.decisions.note == "Focus on H1"
        assert sent.inputs.decisions.actor == "system"
        assert sent.inputs.decisions.decided_by == f"pi:{outcome.consultation_id}"
        assert "Handoff: Check the baselines first" in sent.inputs.params["guidance"]
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert (
            decision.actor == "pi"
            and decision.payload["consultation_id"] == outcome.consultation_id
        )
        assert (await env.consultation(outcome)).applied_decision_id == decision.id


async def test_stage_outcome_send_back_by_pi(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        send_back = next(a for a in outcome.allowed if a.action == "send_back")
        assert send_back.targets == ["hypothesis"]
        response = await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "send_back", "target_stage_key": "hypothesis", "note": "Too broad"},
                handoff=["Narrow to one domain"],
            ),
        )
        assert response.status_code == 200, response.text
        second = env.fakes["hypothesis"].requests[1]
        assert second.iteration == 2
        assert second.inputs.feedback[0].note == "Too broad\nNarrow to one domain"
        assert second.inputs.params["guidance"].count("Handoff: Narrow to one domain") == 1
        (decision,) = await env.rows(StageDecision, StageDecision.action == "send_back")
        assert decision.actor == "pi" and decision.reason == "Because the evidence says so."


async def test_guidance_is_replaced_on_every_stage_start(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        first = next_outcome(env)
        await env.pi.respond(
            first,
            decided(
                first,
                {"action": "send_back", "target_stage_key": "hypothesis"},
                handoff=["First lesson"],
            ),
        )
        second = next_outcome(env)
        await env.pi.respond(
            second,
            decided(
                second,
                {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
                handoff=["Second lesson"],
            ),
        )
        guidance = env.fakes["experiment_design"].requests[0].inputs.params["guidance"]
        assert "Handoff: Second lesson" in guidance
        assert "Handoff: First lesson" not in guidance


async def test_stale_result_ignored(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)
        # The run moved on while the PI was thinking.
        async with env.harness.factory() as db:
            stage = (await db.scalars(select(StageRun))).one()
            stage.status = "STOPPED"
            await db.commit()
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        response = await env.pi.respond(request, decided(request, accept))
        assert response.status_code == 200
        row = await env.consultation(request)
        assert row.status == "stale" and row.result is not None
        assert await env.rows(StageDecision, StageDecision.action == "accept") == []
        retry = await env.client.post(
            env.url(f"/pi/consultations/{request.consultation_id}/retry"), headers=env.csrf()
        )
        assert retry.status_code == 409


async def test_escalation_stops_in_auto_only_for_hard_reasons(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        first = next_outcome(env)
        await env.pi.respond(
            first,
            decided(
                first,
                {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
                escalate={"reason_code": "low_confidence", "message": "Unsure"},
            ),
        )
        assert (await env.consultation(first)).status == "applied"
        notes = await env.rows(PiNote, PiNote.kind == "observation")
        assert "low_confidence" in notes[0].text
        outcome = next_outcome(env)
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "accept"},
                escalate={"reason_code": "charter_conflict", "message": "Conflicts"},
            ),
        )
        assert (await env.consultation(outcome)).status == "applied"
        (decision,) = await env.rows(
            StageDecision, StageDecision.actor == "system", StageDecision.action == "accept"
        )
        assert decision.reason.startswith("auto fallback: charter_conflict: Conflicts")
        (info,) = [
            e
            for e in await env.events("attention.required")
            if e.payload.get("reason") == "auto_fallback"
        ]
        assert info.payload["blocking"] is False and info.payload["code"] == "charter_conflict"


async def test_pi_unavailable_escalates(tmp_path):
    async with pi_env(tmp_path, "light", start=False) as env:
        env.pi.unreachable = True
        response = await env.client.post(
            f"{PROJECTS}/{env.project['id']}/runs",
            json={
                "problem": "Compare two retrieval methods",
                "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                "domains": ["ml"],
                "interaction_mode": "light",
            },
            headers=env.csrf(),
        )
        assert response.status_code == 201, response.text
        env.run = response.json()["data"]
        (row,) = await env.consultations()
        assert row.status == "failed" and row.failure["code"] == "pi_unavailable"
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert "pi_failed" in reasons
        env.pi.unreachable = False
        retry = await env.client.post(
            env.url(f"/pi/consultations/{row.id}/retry"), headers=env.csrf()
        )
        assert retry.status_code == 200, retry.text
        new_id = retry.json()["data"]["consultation_id"]
        assert new_id != str(row.id)
        assert env.pi.last.consultation_id == new_id
        rows = {str(c.id): c.status for c in await env.consultations()}
        assert rows[str(row.id)] == "failed" and rows[new_id] == "sent"


async def _charter_unavailable_start(env, mode):
    env.pi.unreachable = True
    await env.start_run(mode)


async def test_auto_charter_failure_is_retried_once_then_settles(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto", start=False) as env:
        await _charter_unavailable_start(env, "auto")
        (row,) = await env.consultations()
        assert row.status == "failed"
        assert await env.events("attention.required") == []  # nobody is asked in auto
        env.pi.unreachable = False
        await pi_service.sweep(env.harness.app.state)
        rows = await env.consultations()
        assert sorted(c.status for c in rows) == ["failed", "sent"]
        await env.settle_charter()
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
        assert run.charter_status == "settled" and len(env.fakes["hypothesis"].requests) == 1


async def test_auto_charter_failing_twice_skips_it_and_starts_the_first_stage(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto", start=False) as env:
        await _charter_unavailable_start(env, "auto")
        await pi_service.sweep(env.harness.app.state)  # the retry fails as well
        charters = [c for c in await env.consultations() if c.kind == "charter"]
        assert [c.status for c in charters] == ["failed", "failed"]
        await pi_service.sweep(env.harness.app.state)  # no third try
        assert len([c for c in await env.consultations() if c.kind == "charter"]) == 2
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
        assert run.charter_status == "skipped" and run.research_case["charter"] is None
        assert run.research_case["status"] == "settled"  # a case without a dataset settles here
        assert len(env.fakes["hypothesis"].requests) == 1
        assert len(await env.events("pi.charter_skipped")) == 1
        (attention,) = [
            e
            for e in await env.events("attention.required")
            if e.payload.get("reason") == "charter_skipped"
        ]
        assert attention.payload["blocking"] is False
        # The first stage runs and finishes without a charter.
        assert (await env.current())["status"] == "COMPLETED"


async def test_light_charter_failure_waits_for_the_researcher(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "light", start=False) as env:
        await _charter_unavailable_start(env, "light")
        await pi_service.sweep(env.harness.app.state)
        (row,) = await env.consultations()
        assert row.status == "failed"
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert reasons == ["researcher_decision", "pi_failed"]
        async with env.harness.factory() as db:
            assert (await db.get(ResearchRun, env.run_id)).charter_status == "pending"
        assert env.fakes["hypothesis"].requests == []


async def test_override_recorded_in_notebook(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        outcome = next_outcome(env)
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        await env.pi.respond(outcome, decided(outcome, accept))
        stage = await env.current()
        response = await env.client.post(
            env.url(f"/stages/{stage['stage_run_id']}/send-back"),
            json={"target_stage_key": "hypothesis", "reason": "Budget is tight"},
            headers=env.csrf(),
        )
        assert response.status_code == 200, response.text
        assert (await env.consultation(outcome)).status == "overridden"
        (note,) = await env.rows(PiNote, PiNote.kind == "override")
        assert "Budget is tight" in note.text and "sent the stage back" in note.text
        assert note.actor == "user"
        notebook = (await env.client.get(env.url("/pi/notebook"))).json()["data"]
        assert any(n["kind"] == "override" for n in notebook)


async def test_override_keeps_the_researchers_selection_and_note(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        outcome = next_outcome(env)
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}}
        await env.pi.respond(outcome, decided(outcome, accept))
        stage = await env.current()
        response = await env.client.post(
            env.url(f"/stages/{stage['stage_run_id']}/accept"),
            json={
                "selection": {"hypothesis_ids": ["H1"]},
                "note": "Keep the plan small: H1 only.",
                "reason": "Budget is tight",
            },
            headers=env.csrf(),
        )
        assert response.status_code == 200, response.text
        (note,) = await env.rows(PiNote, PiNote.kind == "override")
        assert "selecting hypothesis_ids: H1." in note.text
        assert "recommended accept with hypothesis_ids: H1, H2." in note.text
        assert note.text.endswith("Researcher's note: Keep the plan small: H1 only.")


async def test_directive_in_next_request(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        response = await env.post("/pi/directives", text="Prefer small models")
        assert response.status_code == 201, response.text
        # The first question was asked before the directive: send the stage back for the next one.
        first = next_outcome(env)
        await env.pi.respond(
            first, decided(first, {"action": "send_back", "target_stage_key": "hypothesis"})
        )
        outcome = next_outcome(env)
        assert outcome.consultation_id != first.consultation_id
        entry = next(n for n in outcome.notebook if n.kind == "directive")
        assert entry.actor == "user" and entry.text == "Prefer small models"
        assert entry.entry_id == response.json()["data"]["id"]
        await env.pi.respond(
            outcome, decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        assert (
            "Directive: Prefer small models"
            in env.fakes["experiment_design"].requests[0].inputs.params["guidance"]
        )


async def test_result_idempotent(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        result = decided(
            outcome,
            {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
            usage={"lead": TokenUsage(input_tokens=1_000, output_tokens=0)},
        )
        first = await env.pi.respond(outcome, result)
        second = await env.pi.respond(outcome, result)
        assert first.status_code == second.status_code == 200
        assert second.json()["processed"] is False
        assert len(await env.rows(StageDecision, StageDecision.action == "accept")) == 1
        assert len(env.fakes["experiment_design"].requests) == 1
        assert (await env.consultation(outcome)).tokens_used == 1_000


async def test_result_needs_pi_service_key(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        request = env.pi.of_kind("charter")[0]
        response = await env.pi.respond(
            request, decided(request, {"action": "charter", "charter": CHARTER}), key="wrong"
        )
        assert response.status_code == 401
        assert response.json()["code"] == "SERVICE_KEY_INVALID"


async def test_pi_disabled_keeps_old_behavior(tmp_path):
    async with pi_env(tmp_path, "light", enabled=False) as env:
        assert env.run["current_stage"]["stage_key"] == "hypothesis"
        sent = env.fakes["hypothesis"].requests[0]
        assert sent.interaction_mode == "light"
        assert "guidance" not in sent.inputs.params
        assert env.pi.requests == [] and await env.consultations() == []
        state = (await env.client.get(env.url("/pi"))).json()["data"]
        assert state["enabled"] is False and state["charter_status"] == "none"
        refused = await env.post("/pi/directives", text="hello")
        assert refused.status_code == 409
        assert len(await env.events("attention.required")) >= 1


async def test_secret_not_stored_in_consultation_request(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        assert request.models.lead.api_key.get_secret_value() == "model-test-secret"
        assert env.pi.wire[0]["models"]["lead"]["api_key"] == "model-test-secret"
        (row,) = await env.consultations()
        assert "model-test-secret" not in str(row.request)
        assert row.request["models"]["lead"]["api_key"] is None
        listing = await env.client.get(env.url("/pi/consultations"))
        assert "model-test-secret" not in listing.text


async def test_consultation_tokens_count_against_the_run(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        assert request.token_budget == 4_000_000  # nothing was spent yet
        assert request.situation.budget.limit_tokens == 4_000_000
        await env.pi.respond(
            request,
            decided(
                request,
                {"action": "charter", "charter": CHARTER},
                usage={"lead": TokenUsage(input_tokens=1_000, output_tokens=500)},
            ),
        )
        (row,) = await env.consultations()
        assert row.tokens_used == 1_500
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            assert run.tokens_used == 1_500  # beside whatever the stage runs used (none here)


async def test_consultation_tokens_add_to_the_stage_tokens_and_shrink_the_next_budget(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        async with env.harness.factory() as db:
            stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == env.run_id))
            stage.tokens_used = 10_000
            run = await db.get(ResearchRun, env.run_id)
            run.tokens_used = 10_000
            await db.commit()
        # The first question was asked before the tokens were spent: send the stage back.
        first = next_outcome(env)
        await env.pi.respond(
            first, decided(first, {"action": "send_back", "target_stage_key": "hypothesis"})
        )
        outcome = next_outcome(env)
        assert outcome.consultation_id != first.consultation_id
        # The PI is asked with what the run has left after the stage's tokens.
        assert outcome.token_budget == 4_000_000 - 10_000
        assert outcome.situation.budget.spent_tokens == 10_000
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
                usage={"lead": TokenUsage(input_tokens=700, output_tokens=300)},
            ),
        )
        async with env.harness.factory() as db:
            assert (await db.get(ResearchRun, env.run_id)).tokens_used == 10_000 + 1_000


async def test_consultation_list_exposes_trace_and_one_decision_event(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        await env.pi.respond(
            request,
            decided(
                request,
                {"action": "charter", "charter": CHARTER},
                trace=[
                    {"actor": "pi", "tool": "read_artifact", "summary": "Read H1"},
                    {"actor": "pi", "tool": "search_literature", "summary": "Checked novelty"},
                ],
            ),
        )
        (item,) = (await env.client.get(env.url("/pi/consultations"))).json()["data"]
        assert [step["tool"] for step in item["trace"]] == ["read_artifact", "search_literature"]
        assert "trace" not in item["result"]
        (event,) = await env.events("pi.decision")
        assert event.actor == "pi" and event.event_class == "activity"
        assert event.summary == "The PI decided."
        assert len(await env.events("pi.decision")) == 1


async def test_light_failure_is_advice_and_endorse_reruns(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        await env.settle_charter()
        fake = env.fakes["hypothesis"]
        (engine_run_id,) = fake.states
        await fake.fail(engine_run_id, "llm_error", "Model call failed")
        request = env.pi.of_kind("failure")[0]
        assert request.authority == "advise"
        assert request.situation.failure.code == "llm_error"
        assert [a.action for a in request.allowed] == ["rerun", "stop"]
        await env.pi.respond(request, decided(request, {"action": "rerun"}))
        assert (await env.consultation(request)).status == "awaiting_researcher"
        assert len(fake.requests) == 1
        assert (await env.endorse(request)).status_code == 200
        assert len(fake.requests) == 2
        (decision,) = await env.rows(StageDecision, StageDecision.action == "rerun")
        assert (
            decision.actor == "user"
            and decision.payload["consultation_id"] == request.consultation_id
        )


async def test_endorsing_stop_on_an_already_failed_run_is_recorded(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        await env.settle_charter()
        fake = env.fakes["hypothesis"]
        (engine_run_id,) = fake.states
        await fake.fail(engine_run_id, "llm_error", "Model call failed")
        request = env.pi.of_kind("failure")[0]
        await env.pi.respond(request, decided(request, {"action": "stop"}))
        assert (await env.consultation(request)).status == "awaiting_researcher"
        response = await env.endorse(request)
        assert response.status_code == 200, response.text
        assert (await env.consultation(request)).status == "endorsed"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "stop")
        assert decision.actor == "user"
        assert decision.payload["consultation_id"] == request.consultation_id
        (run,) = await env.rows(ResearchRun, ResearchRun.id == env.run_id)
        assert run.status == "failed"


async def test_close_report_is_only_a_note(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(
            outcome, decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        last = next_outcome(env)
        await env.pi.respond(last, decided(last, {"action": "accept"}))
        close = env.pi.of_kind("close")[0]
        assert [a.action for a in close.allowed] == ["report"]
        await env.pi.respond(
            close, decided(close, {"action": "report"}, brief="Run finished well.")
        )
        row = await env.consultation(close)
        assert row.status == "applied" and row.applied_decision_id is None
        briefs = await env.rows(PiNote, PiNote.kind == "brief")
        assert "Run finished well." in [n.text for n in briefs]
        assert await env.rows(PiNote, PiNote.kind == "decision", PiNote.text.like("report%")) == []


async def test_artifact_catalogue_lists_history_and_inputs(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(
            outcome, decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        second = next_outcome(env)
        roles = {(a.stage_key, a.role) for a in second.artifacts}
        assert ("experiment_design", "primary") in roles
        assert ("hypothesis", "input") in roles
        assert all(a.size_bytes is not None for a in second.artifacts)
        await env.pi.respond(
            second,
            decided(second, {"action": "send_back", "target_stage_key": "hypothesis"}),
        )
        third = next_outcome(env)
        assert ("hypothesis", "history") in {(a.stage_key, a.role) for a in third.artifacts}


@pytest.mark.parametrize("path", ["/pi", "/pi/notebook", "/pi/consultations"])
async def test_pi_reads_need_project_access(tmp_path, path):
    async with pi_env(tmp_path, "light") as env:
        async with env.harness.client() as other:
            await login(env.harness, other, uid="stranger", email="stranger@example.com")
            assert (await other.get(env.url(path))).status_code in {403, 404}


async def _light_outcome(env, **fields):
    await env.settle_charter()
    assert (await env.gate(await env.current(), action="approve")).status_code == 200
    outcome = next_outcome(env)
    accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
    response = await env.pi.respond(outcome, decided(outcome, accept, **fields))
    assert response.status_code == 200, response.text
    return outcome


async def test_endorse_hands_the_handoff_to_the_next_stage(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        outcome = await _light_outcome(env, handoff=["X"])
        assert (await env.endorse(outcome)).status_code == 200
        sent = env.fakes["experiment_design"].requests[0]
        assert "Handoff: X" in sent.inputs.params["guidance"]
        assert (await env.consultation(outcome)).status == "endorsed"


async def test_failed_endorse_leaves_the_recommendation_open(tmp_path, monkeypatch):
    async with pi_env(tmp_path, "light") as env:
        outcome = await _light_outcome(env)

        async def boom(*args, **kwargs):
            raise RuntimeError("engine down")

        monkeypatch.setattr("management.research.pi.apply.apply_decision", boom)
        assert (await env.endorse(outcome)).status_code == 500
        row = await env.consultation(outcome)
        assert row.status == "awaiting_researcher" and row.resolved_at is None


async def test_apply_error_hands_the_decision_to_the_researcher(tmp_path, monkeypatch):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)

        async def boom(*args, **kwargs):
            raise ValueError("engine said no")

        monkeypatch.setattr("management.research.pi.apply.apply_decision", boom)
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        response = await env.pi.respond(request, decided(request, accept))
        assert response.status_code == 200, response.text
        row = await env.consultation(request)
        assert row.status == "awaiting_researcher"
        assert row.result["escalate"]["message"].endswith("ValueError: engine said no")
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert "apply_failed" in reasons


async def test_researcher_override_in_the_apply_window_is_kept(tmp_path, monkeypatch):
    from management.research.pi import apply as pi_apply

    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)
        real = pi_apply._relock
        seen = []

        async def relock(db, model, key):
            if model is PiConsultation:
                seen.append(key)
                if len(seen) == 2:  # the relock after the mid-way commit
                    async with env.harness.factory() as other:
                        row = await other.get(PiConsultation, key)
                        row.status = "overridden"
                        await other.commit()
            return await real(db, model, key)

        monkeypatch.setattr(pi_apply, "_relock", relock)
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        response = await env.pi.respond(request, decided(request, accept))
        assert response.status_code == 200, response.text
        assert (await env.consultation(request)).status == "overridden"
        assert await env.rows(StageDecision, StageDecision.action == "accept") == []


async def test_failed_to_apply_does_not_resurrect_an_overridden_row(tmp_path):
    from management.research.pi import apply as pi_apply

    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        await env.pi.respond(request, decided(request, accept))
        async with env.harness.factory() as db:
            row = await db.get(PiConsultation, UUID(request.consultation_id))
            row.status = "overridden"
            await db.commit()
            await pi_apply._failed_to_apply(
                db,
                env.harness.app.state,
                row.research_run_id,
                row.id,
                row.stage_run_id,
                "apply_failed",
                "late",
                fallback=False,
            )
            await db.commit()
        assert (await env.consultation(request)).status == "overridden"


async def test_stale_result_writes_no_decision_note_or_event(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)
        async with env.harness.factory() as db:
            stage = (await db.scalars(select(StageRun))).one()
            stage.status = "STOPPED"
            await db.commit()
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        await env.pi.respond(request, decided(request, accept, rationale="Looks fine"))
        assert (await env.consultation(request)).status == "stale"
        mine = [
            e
            for e in await env.events("pi.decision")
            if e.payload["consultation_id"] == request.consultation_id
        ]
        assert mine == []
        assert await env.rows(PiNote, PiNote.kind == "decision", PiNote.text.like("accept%")) == []


async def test_result_for_a_finished_run_is_stale(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        request = next_outcome(env)
        async with env.harness.factory() as db:
            (await db.get(ResearchRun, env.run_id)).status = "stopped"
            await db.commit()
        accept = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
        await env.pi.respond(request, decided(request, accept))
        assert (await env.consultation(request)).status == "stale"
        assert await env.rows(StageDecision, StageDecision.action == "accept") == []


async def test_charter_cannot_be_written_on_a_finished_run(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        async with env.harness.factory() as db:
            (await db.get(ResearchRun, env.run_id)).status = "failed"
            await db.commit()
        response = await env.client.put(
            env.url("/pi/charter"), json={"charter": CHARTER}, headers=env.csrf()
        )
        assert response.status_code == 409
        assert "RUN_FINISHED" in response.text


async def test_dispatch_error_after_the_pi_answered_keeps_the_answer(tmp_path):
    from management.research.pi.client import PIUnavailable

    async with pi_env(tmp_path, "light", start=False) as env:
        client = env.harness.app.state.pi_client
        real = client.consult

        async def consult_then_fail(request):
            await real(request)
            await env.pi.respond(
                request, decided(request, {"action": "charter", "charter": CHARTER})
            )
            raise PIUnavailable("connection dropped")

        client.consult = consult_then_fail
        response = await env.client.post(
            f"{PROJECTS}/{env.project['id']}/runs",
            json={
                "problem": "Compare two retrieval methods",
                "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                "domains": ["ml"],
                "interaction_mode": "light",
            },
            headers=env.csrf(),
        )
        assert response.status_code == 201, response.text
        env.run = response.json()["data"]
        (row,) = await env.consultations()
        assert row.status == "awaiting_researcher" and row.failure is None


async def test_a_queued_request_that_no_longer_validates_fails_its_row(tmp_path):
    from management.research.pi.service import dispatch_queued

    async with pi_env(tmp_path, "light") as env:
        (charter,) = await env.consultations()
        stale_id, valid_id = uuid4(), uuid4()
        async with env.harness.factory() as db:
            for id_, extra in ((stale_id, {"critique": {}}), (valid_id, {})):
                db.add(
                    PiConsultation(
                        id=id_,
                        research_run_id=env.run_id,
                        kind="close",
                        authority="pi",
                        status="queued",
                        request={**charter.request, "consultation_id": str(id_), **extra},
                    )
                )
            await db.commit()
        await dispatch_queued(env.harness.app.state, env.run_id)
        async with env.harness.factory() as db:
            stale = await db.get(PiConsultation, stale_id)
            valid = await db.get(PiConsultation, valid_id)
        assert stale.status == "failed" and stale.failure["code"] == "pi_request_invalid"
        assert valid.status != "queued" and valid.failure is None


async def test_retry_a_consultation_stuck_in_sent(tmp_path):
    from datetime import UTC, datetime, timedelta

    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        url = env.url(f"/pi/consultations/{request.consultation_id}/retry")
        assert (await env.client.post(url, headers=env.csrf())).status_code == 409
        async with env.harness.factory() as db:
            row = await db.get(PiConsultation, UUID(request.consultation_id))
            row.sent_at = datetime.now(UTC) - timedelta(minutes=11)
            await db.commit()
        retry = await env.client.post(url, headers=env.csrf())
        assert retry.status_code == 200, retry.text
        old = await env.consultation(request)
        assert old.status == "failed" and old.failure["code"] == "pi_timeout"
        assert retry.json()["data"]["consultation_id"] != request.consultation_id


async def _accept_after_partial_block(env, ids, **fields):
    outcome = await blocked_outcome(env, blocking("item:H1"))
    await env.pi.respond(
        outcome,
        decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ids}}, **fields),
    )
    return outcome


async def test_pi_accept_of_a_blocked_hypothesis_with_a_risk_line_applies(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await _accept_after_partial_block(
            env, ["H1", "H2"], handoff=["Known risk on H1: F1-1, no falsification criterion yet"]
        )
        assert (await env.consultation(outcome)).status == "applied"
        assert len(await env.rows(StageDecision, StageDecision.action == "accept")) == 1


@pytest.mark.parametrize(
    "line", ["Known risk on H1 only", "F1-1 is a known risk", "Known risk on H10: F1-1"]
)
async def test_pi_accept_of_a_blocked_hypothesis_needs_the_id_and_the_finding(tmp_path, line):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await _accept_after_partial_block(env, ["H1", "H2"], handoff=[line])
        row = await env.consultation(outcome)
        assert row.status == "applied"
        assert row.result["escalate"]["reason_code"] == "integrity"
        assert (
            "Blocking findings remain on: H1 (name each in a handoff line"
            in (row.result["escalate"]["message"])
        )
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system"


def _allowed_at(kind, iteration, max_iterations=3, mode="light"):
    config = SimpleNamespace(stage_key="hypothesis", loop_back_to=[])
    app_state = SimpleNamespace(settings=SimpleNamespace(pipelines={"p": [config]}))
    run = SimpleNamespace(pipeline_key="p", iteration=iteration, interaction_mode=mode)
    stage_run = SimpleNamespace(stage_key="hypothesis", config_snapshot={})
    return [
        a.action
        for a in allowed_actions(
            app_state,
            run,
            kind,
            stage_run,
            max_iterations=max_iterations,
            same_stage_send_backs=1,
        )
    ]


def test_a_stage_outcome_at_the_iteration_limit_offers_only_accept():
    assert _allowed_at("stage_outcome", iteration=3) == ["accept"]


def test_a_failure_offers_rerun_and_stop_in_light_and_only_rerun_in_auto():
    assert _allowed_at("failure", iteration=3, mode="light") == ["rerun", "stop"]
    assert _allowed_at("failure", iteration=3, mode="auto") == ["rerun"]


@pytest.mark.parametrize(
    ("line", "stated"),
    [("H1 is a risk: F21", False), ("H1 is a risk: F2", True), ("H1 is a risk: F2-1", False)],
)
def test_risk_stated_matches_finding_ids_as_whole_tokens(line, stated):
    assert _risk_stated([line], "H1", ["F2"]) is stated


SELECT_H = {"action": "accept", "selection_key": "hypothesis_ids"}
SEND_BACK = {"action": "send_back", "targets": ["hypothesis"]}


@pytest.mark.parametrize(
    ("allowed", "handoff", "escalates"),
    [
        ([SELECT_H, SEND_BACK], ["H1 is a known risk: F1-1"], True),
        ([SELECT_H], [], True),
        ([SELECT_H], ["H1 is a known risk: F1-1"], False),
    ],
)
async def test_pi_accept_over_a_whole_artifact_block_needs_no_send_back_and_a_risk_line(
    tmp_path, allowed, handoff, escalates
):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        (engine_run_id,) = env.fakes["hypothesis"].states
        await env.fakes["hypothesis"].open_review_gate(engine_run_id, findings=blocking("artifact"))
        async with env.harness.factory() as db:
            stage_run = (await db.scalars(select(StageRun))).one()
            consultation = SimpleNamespace(kind="stage_outcome", request={"allowed": allowed})
            request = SimpleNamespace(consultation_id="x")
            result = decided(
                request,
                {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
                handoff=handoff,
            )
            escalation = await check_decision(
                db, env.harness.app.state, consultation, stage_run, result
            )
        if escalates:
            assert escalation is not None and escalation.reason_code == "integrity"
            assert "whole artifact" in escalation.message
        else:
            assert escalation is None


async def test_pi_accept_over_a_whole_artifact_needs_evidence_block_is_allowed(tmp_path):
    findings = blocking("artifact")
    findings.findings = [findings.findings[0].model_copy(update={"kind": "needs_evidence"})]
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await env.settle_charter()
        (engine_run_id,) = env.fakes["hypothesis"].states
        await env.fakes["hypothesis"].open_review_gate(engine_run_id, findings=findings)
        async with env.harness.factory() as db:
            stage_run = (await db.scalars(select(StageRun))).one()
            consultation = SimpleNamespace(
                kind="stage_outcome",
                request={"allowed": [{"action": "accept", "selection_key": "hypothesis_ids"}]},
            )
            result = decided(
                SimpleNamespace(consultation_id="x"),
                {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}},
            )
            escalation = await check_decision(
                db, env.harness.app.state, consultation, stage_run, result
            )
        assert escalation is None


async def test_a_second_send_back_to_the_same_stage_is_not_offered(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        first = next_outcome(env)
        send_back = next(a for a in first.allowed if a.action == "send_back")
        assert send_back.targets == ["hypothesis"]
        await env.pi.respond(
            first, decided(first, {"action": "send_back", "target_stage_key": "hypothesis"})
        )
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            stage = await db.scalar(
                select(StageRun)
                .where(StageRun.research_run_id == env.run_id)
                .order_by(StageRun.created_at.desc())
            )
            sent_back = await same_stage_send_backs(db, run, stage)
            allowed = allowed_actions(
                env.harness.app.state,
                run,
                "stage_outcome",
                stage,
                max_iterations=3,
                same_stage_send_backs=sent_back,
            )
        assert sent_back == 1
        assert [a.action for a in allowed] == ["accept"]


async def test_the_guidance_has_no_lines_from_the_case_or_the_charter(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        sent = env.fakes["hypothesis"].requests[0]
        assert "guidance" not in sent.inputs.params  # no directive, hand-off or obligation yet
        assert set(sent.inputs.params) == {"case"}
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            assert await build_guidance(db, run, "hypothesis") == []
            add_note(db, run, "directive", "Small models only", "user")
            await db.flush()
            lines = await build_guidance(db, run, "hypothesis")
    assert lines == ["Directive: Small models only"]  # still no question, topic or criteria


async def test_the_pi_request_carries_the_case_and_the_domain_from_it(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        assert request.case.status == "draft" and request.case.charter is None
        assert request.case.problem.text == "Compare two retrieval methods"
        assert request.case.intent.kind == "compare" and request.case.domains == ["ml"]
        assert request.profile.domain == "ml"
        assert request.charter is None and "topic" not in request.model_dump()
        await env.settle_charter()
        later = env.pi.of_kind("stage_outcome")
        assert all(item.case.status == "settled" and item.charter for item in later)


async def test_the_profile_domain_is_the_first_case_domain_in_lower_case(tmp_path):
    async with pi_env(tmp_path, "light", start=False) as env:
        response = await env.client.post(
            f"{PROJECTS}/{env.project['id']}/runs",
            json={
                "problem": "Compare two retrieval methods",
                "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                "domains": ["Information Retrieval", "ml"],
                "interaction_mode": "light",
            },
            headers=env.csrf(),
        )
        assert response.status_code == 201, response.text
        request = env.pi.of_kind("charter")[0]
        assert request.profile.domain == "information retrieval"
        env.run = response.json()["data"]
        await env.settle_charter()
        # The domain of the stored charter comes from the case too; the PI does not choose it.
        async with env.harness.factory() as db:
            case = (await db.get(ResearchRun, env.run_id)).research_case
        assert case["charter"]["profile"]["domain"] == "information retrieval"


async def test_a_settled_case_refuses_a_new_charter(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        first = await env.client.put(
            env.url("/pi/charter"), json={"charter": CHARTER}, headers=env.csrf()
        )
        assert first.status_code == 200, first.text
        assert first.json()["data"]["charter"]["objectives"] == CHARTER["objectives"]
        again = await env.client.put(
            env.url("/pi/charter"),
            json={"charter": CHARTER | {"objectives": ["Another aim"]}},
            headers=env.csrf(),
        )
        assert again.status_code == 409
        assert again.json()["error"]["code"] == "CASE_SETTLED"
        assert "POST .../case/amendments" in again.json()["message"]
        async with env.harness.factory() as db:
            case = (await db.get(ResearchRun, env.run_id)).research_case
        assert case["charter"]["objectives"] == CHARTER["objectives"]
        assert case["version"] == 2  # the second write changed nothing


async def test_a_skipped_charter_gives_the_pi_a_stand_in_built_from_the_case(tmp_path, monkeypatch):
    from management.research.pi.context import charter_for

    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with pi_env(tmp_path, "auto", start=False) as env:
        await _charter_unavailable_start(env, "auto")
        await pi_service.sweep(env.harness.app.state)  # the retry fails as well
        await pi_service.sweep(env.harness.app.state)  # no third try: the charter is skipped
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            assert run.charter_status == "skipped"
            stand_in = charter_for(run)
        assert stand_in.objectives == ["Compare two retrieval methods"]
        assert run.research_case["charter"] is None  # the stand-in is not stored


async def test_pi_accept_of_a_blocked_hypothesis_escalates(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await _accept_after_partial_block(env, ["H1", "H2"])
        row = await env.consultation(outcome)
        assert row.status == "applied"
        assert row.result["escalate"]["reason_code"] == "integrity"
        assert "H1" in row.result["escalate"]["message"]
        # The fallback accepts what the review does not block, and says why in the handoff.
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "system"
        assert decision.payload["selection"] == {"hypothesis_ids": ["H2"]}
        assert row.result["handoff"][0].startswith("Auto fallback accepted this stage: integrity:")
        assert "F1-1: No falsification criterion - known risk" in row.result["handoff"][1]


async def test_pi_accept_of_clean_hypotheses_applies(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await _accept_after_partial_block(env, ["H2"])
        assert (await env.consultation(outcome)).status == "applied"
        assert len(await env.rows(StageDecision, StageDecision.action == "accept")) == 1


async def pi_result_with_tokens(env, tokens):
    """A stage runs; the PI answers a later question with `tokens` of its own."""
    await env.settle_charter()
    async with env.harness.factory() as db:
        stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == env.run_id))
        assert stage.status == "RUNNING" and stage.engine_run_id
        run = await db.get(ResearchRun, env.run_id)
        run.token_budget = 100_000
        await request_consultation(db, env.harness.app.state, run, "stage_outcome", stage_run=stage)
        await flush_consultations(db, env.harness.app.state, env.run_id)
    request = env.pi.of_kind("stage_outcome")[-1]
    response = await env.pi.respond(
        request,
        decided(
            request,
            {"action": "report"},
            usage={"lead": TokenUsage(input_tokens=tokens, output_tokens=0)},
        ),
    )
    assert response.status_code == 200, response.text
    return stage


async def test_pi_tokens_past_the_budget_pause_the_running_stage(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        stage = await pi_result_with_tokens(env, 100_000)
        async with env.harness.factory() as db:
            assert (await db.get(ResearchRun, env.run_id)).status == "budget_exceeded"
        assert env.fakes["hypothesis"].pauses == [stage.engine_run_id]


async def test_pi_tokens_within_the_budget_do_not_pause(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await pi_result_with_tokens(env, 40_000)
        async with env.harness.factory() as db:
            assert (await db.get(ResearchRun, env.run_id)).status != "budget_exceeded"
        assert env.fakes["hypothesis"].pauses == []


async def test_a_clean_pi_note_reaches_the_notebook_and_the_project_record(tmp_path):
    clean = {"kind": "lesson", "text": "the first hypothesis needs a sharper outcome"}
    unclean = {"kind": "risk", "text": "the sample held 12 rows"}
    async with pi_env(tmp_path, "light") as env:
        await _light_outcome(env, notebook=[clean, unclean])
        notebook = (await env.client.get(env.url("/pi/notebook"))).json()["data"]
        assert {"lesson", "risk"} <= {n["kind"] for n in notebook}
        assert set(notebook[0]) == {
            "id",
            "kind",
            "text",
            "stage_key",
            "actor",
            "consultation_id",
            "created_at",
        }
        async with env.harness.factory() as db:
            notes = [
                r.payload
                for r in await db.scalars(select(ProjectRecord).where(ProjectRecord.kind == "note"))
            ]
    texts = {n["text"]: n["note_kind"] for n in notes}
    assert texts[clean["text"]] == "lesson"
    assert unclean["text"] not in texts
