"""The AI PI in the Platform: charter, routing by authority, applying, overriding."""

import json
from datetime import UTC, datetime
from uuid import UUID

import pytest
from logos_contract import Anchor, ConsultationResult, Finding, ReviewFindings, TokenUsage
from sqlalchemy import select

from management.research import explorations, orchestrator
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.jobs.models import ResearchSeal
from management.research.models import (
    ExplorationNote,
    PiConsultation,
    PiNote,
    ResearchRun,
    StageDecision,
    StageRun,
)
from management.research.pi import apply, context
from management.research.pi.service import flush_consultations, request_consultation
from tests.helpers.identity import login
from tests.helpers.pi_env import (
    blocked_outcome,
    blocking,
    decided,
    next_outcome,
    pi_env,
)
from tests.helpers.research import RUN_BUDGET
from tests.helpers.split_seed import seed_split, table_csv

pytestmark = pytest.mark.slow


async def test_light_run_starts_at_once_and_its_gate_goes_to_the_researcher(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        assert env.pi.of_kind("charter") == []
        stage = await env.current()
        assert stage["status"] == "RUNNING" and stage["open_gate"] is not None
        assert await env.consultations() == []
        events = await env.events("attention.required")
        assert events[-1].payload["gate_id"] == stage["open_gate"]["gate_id"]
        response = await env.gate(stage, action="approve")
        assert response.status_code == 200, response.text
        assert (await env.current())["status"] == "COMPLETED"
        (decision,) = await env.rows(StageDecision, StageDecision.action == "approve")
        assert decision.actor == "user" and decision.decided_by_user_id is not None
        assert env.pi.of_kind("stage_outcome")[0].authority == "advise"


async def _accept(env, stage, selection):
    return await env.client.post(
        env.url(f"/stages/{stage['stage_run_id']}/accept"),
        json={"selection": selection},
        headers=env.csrf(),
    )


@pytest.mark.parametrize("pi_on", [True, False])
async def test_light_stage_carries_the_pi_advice_and_one_accept_moves_on(tmp_path, pi_on):
    async with pi_env(tmp_path, "light", enabled=pi_on) as env:
        stage = await env.current()
        assert (await env.gate(stage, action="approve")).status_code == 200
        stage = await env.current()
        assert stage["status"] == "COMPLETED"
        selection = {"hypothesis_ids": ["H1"]}
        if pi_on:
            outcome = next_outcome(env)
            assert stage["pi_advice"]["state"] == "pending"
            accept = {"action": "accept", "selection": selection}
            await env.pi.respond(outcome, decided(outcome, accept))
            advice = (await env.current())["pi_advice"]
            assert advice["state"] == "ready" and advice["action"] == "accept"
            assert advice["consultation_id"] == outcome.consultation_id
        else:
            assert stage["pi_advice"] is None
        response = await _accept(env, stage, selection)
        assert response.status_code == 200, response.text
        (decision,) = await env.rows(StageDecision, StageDecision.action == "accept")
        assert decision.actor == "user" and decision.decided_by_user_id is not None
        assert len(env.fakes["experiment_design"].requests) == 1


async def test_a_light_pi_that_fails_shows_degraded_advice_and_blocks_nothing(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        stage = await env.current()
        assert (await env.gate(stage, action="approve")).status_code == 200
        outcome = next_outcome(env)
        failed = ConsultationResult.model_validate(
            {
                "consultation_id": outcome.consultation_id,
                "status": "failed",
                "failure": {"code": "pi_failed", "message": "model down"},
            }
        )
        await env.pi.respond(outcome, failed)
        advice = (await env.current())["pi_advice"]
        assert advice["state"] == "degraded"
        assert advice["consultation_id"] == outcome.consultation_id
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert "pi_failed" not in reasons
        accepted = await _accept(env, stage, {"hypothesis_ids": ["H1"]})
        assert accepted.status_code == 200, accepted.text


@pytest.mark.parametrize(("mode", "asked"), [("light", False), ("auto", True)])
async def test_only_auto_mode_asks_the_pi_about_a_failed_stage(tmp_path, mode, asked):
    async with pi_env(tmp_path, mode) as env:
        await env.settle_charter()
        (engine_run_id,) = env.fakes["hypothesis"].states
        await env.fakes["hypothesis"].fail(engine_run_id, "internal_error", "Failed")
        assert (await env.current())["status"] == "FAILED"
        assert bool(env.pi.of_kind("failure")) is asked
        if not asked:
            events = await env.events("attention.required")
            assert events[-1].payload["stage_run_id"] is not None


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


async def test_pi_unavailable_shows_degraded_advice_and_can_be_asked_again(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        env.pi.unreachable = True
        stage = await env.current()
        assert (await env.gate(stage, action="approve")).status_code == 200
        (row,) = await env.consultations()
        assert row.status == "failed" and row.failure["code"] == "pi_unavailable"
        assert (await env.current())["pi_advice"]["state"] == "degraded"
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


ACCEPT = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}


async def _outcome_request(env):
    """A light run's stage completes at the researcher's approval; the PI is asked about it."""
    stage = await env.current()
    assert (await env.gate(stage, action="approve")).status_code == 200
    return next_outcome(env)


async def test_result_needs_pi_service_key(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = await _outcome_request(env)
        response = await env.pi.respond(request, decided(request, ACCEPT), key="wrong")
        assert response.status_code == 401
        assert response.json()["code"] == "SERVICE_KEY_INVALID"


async def test_the_pi_calls_its_model_through_the_gateway_and_never_holds_the_key(tmp_path):
    import httpx
    from sqlalchemy import update

    from management.research.models import ModelLease, ModelProfile

    async with pi_env(tmp_path, "light") as env:
        request = await _outcome_request(env)
        lead = request.models.lead
        lease = lead.api_key.get_secret_value()
        assert lease != "model-test-secret"
        assert lead.base_url.endswith("/model-gateway/review")
        assert "model-test-secret" not in json.dumps(env.pi.wire)
        (row,) = await env.consultations()
        assert "model-test-secret" not in str(row.request)
        assert row.request["models"]["lead"]["api_key"] is None
        listing = await env.client.get(env.url("/pi/consultations"))
        assert "model-test-secret" not in listing.text

        seen = []

        def provider(sent: httpx.Request) -> httpx.Response:
            seen.append(sent.headers["authorization"])
            usage = {"prompt_tokens": 5, "completion_tokens": 2}
            return httpx.Response(200, json={"choices": [], "usage": usage})

        env.harness.app.state.model_gateway_transport = httpx.MockTransport(provider)
        async with env.harness.factory() as db:
            await db.execute(update(ModelProfile).values(base_url="https://provider.test/v1"))
            await db.commit()

        async def call():
            return await env.client.post(
                "/api/v1/model-gateway/review/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": f"Bearer {lease}"},
            )

        assert (await call()).status_code == 200
        assert seen == ["Bearer model-test-secret"]
        leases = await env.rows(ModelLease, ModelLease.consultation_id == row.id)
        assert [(x.role, x.calls, x.input_tokens, x.output_tokens) for x in leases] == [
            ("review", 1, 5, 2)
        ]
        # A decided consultation ends its lease.
        await env.pi.respond(request, decided(request, ACCEPT))
        refused = await call()
        assert refused.status_code == 403, refused.text
        assert seen == ["Bearer model-test-secret"]


async def test_consultation_tokens_count_against_the_run(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = await _outcome_request(env)
        assert request.token_budget == RUN_BUDGET  # nothing was spent yet
        assert request.situation.budget.limit_tokens == RUN_BUDGET
        await env.pi.respond(
            request,
            decided(
                request,
                ACCEPT,
                usage={"lead": TokenUsage(input_tokens=1_000, output_tokens=500)},
            ),
        )
        (row,) = [c for c in await env.consultations() if c.kind == "stage_outcome"]
        assert row.tokens_used == 1_500
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            assert run.tokens_used == 1_500  # beside whatever the stage runs used (none here)


@pytest.mark.parametrize("path", ["/pi", "/pi/notebook", "/pi/consultations"])
async def test_pi_reads_need_project_access(tmp_path, path):
    async with pi_env(tmp_path, "light") as env:
        async with env.harness.client() as other:
            await login(env.harness, other, uid="stranger", email="stranger@example.com")
            assert (await other.get(env.url(path))).status_code in {403, 404}


async def _accept_after_partial_block(env, ids, **fields):
    outcome = await blocked_outcome(env, blocking("item:H1"))
    await env.pi.respond(
        outcome,
        decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ids}}, **fields),
    )
    return outcome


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


async def test_directive_in_next_request(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        response = await env.post("/pi/directives", text="Prefer small models")
        assert response.status_code == 201, response.text
        # The first question was asked before the directive: send the stage back for the next one.
        first = next_outcome(env)
        assert (await env.send_back(first)).status_code == 200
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


async def _design_outcome(env):
    """The PI accepts the hypotheses; the outcome of the experiment design stage is returned."""
    await env.settle_charter()
    first = next_outcome(env)
    await env.pi.respond(
        first, decided(first, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
    )
    outcome = next_outcome(env)
    assert outcome.situation.stage_key == "experiment_design"
    return outcome


async def test_the_pi_is_not_offered_a_rerun_of_a_stage_that_already_opened_its_results(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        outcome = await _design_outcome(env)
        stage_id = UUID(outcome.situation.stage_run_id)

        async def targets():
            async with env.harness.factory() as db:
                stage = await db.get(StageRun, stage_id)
                run = await db.get(ResearchRun, env.run_id)
                found, _ = await context.outcome_options(db, env.harness.app.state, run, stage)
            return found

        assert await targets() == ["hypothesis", "experiment_design"]
        async with env.harness.factory() as db:
            now = datetime.now(UTC)
            db.add(
                EnvelopeUnseal(
                    research_run_id=env.run_id,
                    lock_id="analysis-lock",
                    unsealed_at=now,
                    last_confirmatory_at=now,
                    approved_by="user",
                )
            )
            await db.commit()
        assert await targets() == ["hypothesis"]  # an earlier stage can still be repaired


async def test_auto_pi_sends_the_stage_back_with_the_result_as_evidence(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        outcome = await _design_outcome(env)
        assert {a.action: a.targets for a in outcome.allowed} == {
            "accept": [],
            "send_back": ["hypothesis", "experiment_design"],
        }
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "send_back", "target_stage_key": "hypothesis", "note": "Odd plan"},
            ),
        )
        (decision,) = await env.rows(StageDecision, StageDecision.action == "send_back")
        assert decision.actor == "pi" and decision.payload["target_stage_key"] == "hypothesis"
        (design,) = await env.rows(StageRun, StageRun.stage_key == "experiment_design")
        published = design.config_snapshot["published_artifact_id"]
        assert decision.payload["artifact_ids"] == [published]
        feedback = env.fakes["hypothesis"].requests[-1].inputs.feedback
        assert [(f.source_stage_key, f.artifact_ids) for f in feedback] == [
            ("experiment_design", [published])
        ]
        assert len(await env.rows(StageRun, StageRun.stage_key == "hypothesis")) == 2


async def test_auto_pi_sends_a_stage_back_to_itself_to_repair_its_own_plan(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        review = ReviewFindings(
            round=1,
            reviewed_artifact_id="x",
            reviewer_model="review",
            findings=[
                Finding(
                    finding_id=finding_id,
                    anchor=Anchor(locator=locator),
                    severity="major",
                    issue=issue,
                    author="reviewer",
                )
                for finding_id, locator, issue in (
                    ("F1-1", "plan:margin", "No smallest effect of interest"),
                    ("F1-2", "plan:power", "Power not stated"),
                )
            ],
            passed=True,
        )
        env.fakes["experiment_design"].script_findings = review
        outcome = await _design_outcome(env)
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {
                    "action": "send_back",
                    "target_stage_key": "experiment_design",
                    "note": "State the smallest effect of interest",
                },
                handoff=["Repair the margin the reviewer flagged in F1-1"],
            ),
        )
        (decision,) = await env.rows(StageDecision, StageDecision.action == "send_back")
        assert decision.actor == "pi"
        assert decision.payload["target_stage_key"] == "experiment_design"
        assert decision.payload["mode"] == "revise"
        rows = await env.rows(StageRun, StageRun.stage_key == "experiment_design")
        assert len(rows) == 2
        assert len(await env.rows(StageRun, StageRun.stage_key == "hypothesis")) == 1
        (started,) = await env.events("iteration.started")
        assert started.payload["target_stage_key"] == "experiment_design"
        assert started.payload["mode"] == "revise"
        sent = env.fakes["experiment_design"].requests[-1].inputs
        assert sent.revision is True
        (feedback,) = sent.feedback
        assert feedback.note.startswith("State the smallest effect of interest")
        # Only the finding the decision names reaches the revision, in the reviewer's words.
        assert [(f.anchor.locator, f.issue, f.author) for f in feedback.findings] == [
            ("plan:margin", "No smallest effect of interest", "pi")
        ]


async def test_auto_pi_send_back_to_an_undeclared_stage_is_refused(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        outcome = await _design_outcome(env)
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "send_back", "target_stage_key": "dataset", "note": "Start over"},
            ),
        )
        row = await env.consultation(outcome)
        assert row.result["escalate"]["reason_code"] == "cannot_decide"
        assert await env.rows(StageDecision, StageDecision.action == "send_back") == []
        assert len(await env.rows(StageRun, StageRun.stage_key == "hypothesis")) == 1


async def test_auto_pi_explore_stores_a_note_and_asks_again(tmp_path, monkeypatch):
    async def explorer(db, app_state, run, user_id, question):
        note = ExplorationNote(
            research_run_id=run.id,
            question=question,
            split_digest="d" * 64,
            status="ok",
            rows=[{"group": "A", "mean": 1.5}],
            row_count=1,
            columns=["group", "mean"],
            created_by=user_id,
        )
        db.add(note)
        await db.flush()
        return note

    monkeypatch.setattr(explorations, "ask", explorer)
    async with pi_env(tmp_path, "auto", explorer_url="http://explorer.test") as env:
        await env.settle_charter()
        async with env.harness.factory() as db:
            # the real precondition: an accepted dataset stage whose snapshot decided the split
            await seed_split(env.harness, db, await db.get(ResearchRun, env.run_id), table_csv())
        first = next_outcome(env)
        await env.pi.respond(
            first, decided(first, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        outcome = next_outcome(env)
        assert "explore" in {a.action for a in outcome.allowed}
        await env.pi.respond(
            outcome, decided(outcome, {"action": "explore", "question": "Mean by group?"})
        )
        (note,) = await env.rows(ExplorationNote)
        assert (note.question, note.status) == ("Mean by group?", "ok")
        assert (await env.consultation(outcome)).status == "applied"
        again = next_outcome(env)
        assert again.consultation_id != outcome.consultation_id
        assert again.situation.stage_run_id == outcome.situation.stage_run_id
        assert [(e.question, e.rows) for e in again.explorations] == [
            ("Mean by group?", [{"group": "A", "mean": 1.5}])
        ]
        assert len(await env.events("pi.explored")) == 1


async def test_a_stale_explore_the_route_would_refuse_is_refused_before_it_is_asked(tmp_path):
    async with pi_env(tmp_path, "auto", explorer_url="http://explorer.test") as env:
        await env.settle_charter()
        async with env.harness.factory() as db:
            await seed_split(env.harness, db, await db.get(ResearchRun, env.run_id), table_csv())
        first = next_outcome(env)
        await env.pi.respond(
            first, decided(first, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        outcome = next_outcome(env)
        assert "explore" in {a.action for a in outcome.allowed}
        # the dataset stage stops being accepted after the advice was asked for
        async with env.harness.factory() as db:
            for row in await db.scalars(select(StageRun).where(StageRun.engine_key == "dataset")):
                row.status = "COMPLETED"
            await db.commit()
        await env.pi.respond(
            outcome, decided(outcome, {"action": "explore", "question": "Mean by group?"})
        )
        row = await env.consultation(outcome)
        assert row.result["escalate"]["reason_code"] == "cannot_decide"
        assert await env.rows(ExplorationNote) == []


async def test_a_pi_accept_that_locks_the_plan_is_still_the_researchers(tmp_path, monkeypatch):
    async def locks(db, run, stage_run):
        return True

    async with pi_env(tmp_path, "auto") as env:
        outcome = await _design_outcome(env)
        monkeypatch.setattr(apply, "seals_on_accept", locks)
        monkeypatch.setattr(orchestrator, "seals_on_accept", locks)
        await env.pi.respond(outcome, decided(outcome, {"action": "accept"}))
        row = await env.consultation(outcome)
        # The PI and then the auto fallback are refused; the researcher is left to lock.
        assert row.result["escalate"]["reason_code"] == "cannot_decide"
        assert row.status == "awaiting_researcher"
        assert (
            await env.rows(
                StageDecision,
                StageDecision.action == "accept",
                StageDecision.stage_run_id == UUID(outcome.situation.stage_run_id),
            )
            == []
        )
        assert await env.rows(ResearchSeal) == []
