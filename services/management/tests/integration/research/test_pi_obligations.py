"""A completed stage goes straight to the stage outcome; obligations, notes and run totals."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from management.research.models import PiConsultation, PiNote, ResearchRun
from management.research.pi import context
from tests.helpers.pi_env import blocked_outcome, blocking, decided, next_outcome, pi_env
from tests.helpers.projects import PROJECTS

pytestmark = pytest.mark.slow

ACCEPT_H1 = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
RISK_LINE = "Known risk on H1: F1-1, no falsification criterion yet"


async def close_stage_outcome(env):
    """Leave no open consultation, so a researcher decision finds nothing the PI was asked."""
    async with env.harness.factory() as db:
        rows = await db.scalars(
            select(PiConsultation).where(PiConsultation.kind == "stage_outcome")
        )
        for row in rows:
            row.status = "stale"
        await db.commit()


# --- the stage outcome and notes ----------------------------------------------------------


async def test_a_completed_stage_goes_straight_to_the_stage_outcome(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        assert [r.kind for r in env.pi.requests][-1] == "stage_outcome"


async def test_the_researcher_is_told_at_once_when_the_stage_outcome_is_theirs(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        (event,) = [
            e
            for e in await env.events("attention.required")
            if e.payload.get("reason") == "stage_completed"
        ]
        assert event.payload["kind"] == "stage_outcome"
        assert event.payload["text"] == "The stage is complete."


async def test_no_early_attention_when_the_pi_decides_the_outcome(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        reasons = [e.payload.get("reason") for e in await env.events("attention.required")]
        assert "stage_completed" not in reasons


async def test_a_researcher_decision_before_the_pi_answers_is_kept(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        await close_stage_outcome(env)
        stage = await env.current()
        response = await env.post(
            f"/stages/{stage['stage_run_id']}/accept", selection={"hypothesis_ids": ["H1"]}
        )
        assert response.status_code == 200, response.text
        (note,) = await env.rows(PiNote, PiNote.kind == "override")
        assert note.text == (
            "The researcher decided before the PI: accepted the stage, "
            "selecting hypothesis_ids: H1."
        )
        assert note.stage_key == "hypothesis"


async def test_a_send_back_note_is_kept_when_the_pi_has_no_open_question(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        await env.settle_charter()
        assert (await env.gate(await env.current(), action="approve")).status_code == 200
        await close_stage_outcome(env)
        stage = await env.current()
        response = await env.post(
            f"/stages/{stage['stage_run_id']}/send-back",
            target_stage_key="hypothesis",
            note="Make H1's prediction a number.",
            reason="Too vague.",
        )
        assert response.status_code == 200, response.text
        (note,) = await env.rows(PiNote, PiNote.kind == "override")
        assert "sent the stage back to hypothesis" in note.text
        assert note.text.endswith("Researcher's note: Make H1's prediction a number.")


# --- models and tokens --------------------------------------------------------------------


async def test_the_pi_runs_on_the_review_model_and_its_tokens_are_counted(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = env.pi.of_kind("stage_outcome")[0]
        assert outcome.models.lead.model == "review"
        usage = {"lead": {"input_tokens": 1_000, "output_tokens": 200}}
        await env.pi.respond(outcome, decided(outcome, ACCEPT_H1, usage=usage))
        assert (await env.consultation(outcome)).tokens_used == 1_200


# --- obligations --------------------------------------------------------------------------


async def accept_over_the_risk(env):
    outcome = await blocked_outcome(env, blocking("item:H1"))
    await env.pi.respond(
        outcome,
        decided(
            outcome,
            {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}},
            handoff=[RISK_LINE],
        ),
    )
    assert (await env.consultation(outcome)).status == "applied"


async def obligations(env):
    return (await env.rows(ResearchRun, ResearchRun.id == env.run_id))[0].obligations


async def test_an_accepted_blocking_finding_becomes_an_obligation_for_the_next_stage(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await accept_over_the_risk(env)
        (item,) = await obligations(env)
        assert item == {
            "obligation_id": "R1",
            "source_stage_key": "hypothesis",
            "item_id": "H1",
            "finding_id": "F1-1",
            "text": "No falsification criterion",
            "target_stage_key": "experiment_design",
            "status": "open",
            "locator": None,
            "note": None,
            "checked_by": None,
        }
        guidance = env.fakes["experiment_design"].requests[0].inputs.params["guidance"]
        assert (
            "Known risk R1 (from hypothesis, H1, finding F1-1): No falsification criterion. "
            "State in your output how it is controlled."
        ) in guidance
        overview = (await env.client.get(env.url("/pi"))).json()["data"]
        assert [o["obligation_id"] for o in overview["obligations"]] == ["R1"]


async def test_a_blocking_finding_on_the_whole_artifact_is_a_known_risk_not_a_send_back(tmp_path):
    # A harness stage anchors its findings to `<object>.<field>`, never to an item.
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        findings = blocking("greeting.text", "F1", "A reader sees no sign the greeting was chosen")
        outcome = await blocked_outcome(env, findings)
        assert [a.action for a in outcome.allowed] == ["accept"]
        await env.pi.respond(
            outcome,
            decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}}),
        )
        assert (await env.consultation(outcome)).status == "applied"
        (item,) = await obligations(env)
        assert (item["item_id"], item["finding_id"], item["status"]) == (None, "F1", "open")
        assert item["target_stage_key"] == "experiment_design"
        quality = (await env.client.get(env.url())).json()["data"]["quality"]
        assert quality["blocking"] == 1 and quality["obligations_open"] == 1


async def test_a_clean_accept_creates_no_obligation(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await blocked_outcome(env, blocking("item:H1"))
        await env.pi.respond(
            outcome, decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H2"]}})
        )
        assert await obligations(env) == []
        params = env.fakes["experiment_design"].requests[0].inputs.params
        assert not any(line.startswith("Known risk") for line in params.get("guidance", []))


# --- inputs of the next stage and the run API ---------------------------------------------


async def test_the_next_stage_gets_the_other_artifacts_its_engine_accepts(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False, start=False) as env:
        experiment_design = env.fakes["experiment_design"]
        experiment_design.capabilities.input_schemas = [
            "hypothesis.hypotheses/v2",
            "review.findings/v1",
            "hypothesis.evidence/v1",
        ]
        await env.start_run("auto")
        await env.settle_charter()
        fake = env.fakes["hypothesis"]
        (engine_run_id,) = fake.states
        body = json.dumps({"schema_version": "hypothesis.evidence/v1", "cards": []}).encode()
        for _ in range(2):
            await fake._upload(engine_run_id, "hypothesis.evidence/v1", body)
        await fake._upload(engine_run_id, "pipeline.recommendation/v1", b"{}")
        await fake.open_review_gate(engine_run_id)
        outcome = next_outcome(env)
        await env.pi.respond(outcome, decided(outcome, ACCEPT_H1))
        refs = experiment_design.requests[0].inputs.artifacts
        assert [(r.schema_id, r.primary) for r in refs] == [
            ("hypothesis.hypotheses/v2", True),
            ("hypothesis.evidence/v1", False),
            ("review.findings/v1", False),
        ]
        assert refs[1].version == 2
        assert refs[1].sha256 == hashlib.sha256(body).hexdigest()


async def test_the_run_api_reports_the_budget_and_the_tokens_used(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        url = f"{PROJECTS}/{env.project['id']}/runs"
        data = (await env.client.get(env.url())).json()["data"]
        assert (data["token_budget"], data["tokens_used"]) == (30_000_000, 0)
        async with env.harness.factory() as db:
            (await db.get(ResearchRun, env.run_id)).tokens_used = 12_345
            await db.commit()
        assert (await env.client.get(env.url())).json()["data"]["tokens_used"] == 12_345
        listed = (await env.client.get(url)).json()["data"]
        assert [item["tokens_used"] for item in listed] == [12_345]


async def test_every_user_directive_stays_in_the_notebook_however_old(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        base = datetime.now(UTC) - timedelta(days=1)
        async with env.harness.factory() as db:
            for n in range(context.NOTEBOOK_LIMIT + 10):
                directive = n == 0
                db.add(
                    PiNote(
                        research_run_id=env.run_id,
                        kind="directive" if directive else "observation",
                        text=f"note {n}",
                        actor="user" if directive else "pi",
                        created_at=base + timedelta(seconds=n),
                    )
                )
            db.add(
                PiNote(
                    research_run_id=env.run_id,
                    kind="directive",
                    text="pi directive",
                    actor="pi",
                    created_at=base,
                )
            )
            await db.commit()
            run = await db.get(ResearchRun, env.run_id)
            entries = await context.notebook_entries(db, run)
        texts = [entry.text for entry in entries]
        assert texts[0] == "note 0" and "pi directive" not in texts
        assert len(texts) == context.NOTEBOOK_LIMIT + 1
        assert texts[1:] == sorted(texts[1:], key=lambda t: int(t.split()[-1]))
