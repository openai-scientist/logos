"""A completed stage the next one cannot start from: the PI is not asked, the primary artifact
carries a stage_gap signal, a researcher is told what is missing and an automatic run ends."""

from logos_contract.artifacts import SignalKind
from sqlalchemy import select

from management.research.models import PiConsultation, ResearchRun, RunArtifact
from tests.helpers.pi_env import next_outcome, pi_env

LOCK = "experiment_design.lock/v1"


def _require(env, schemas):
    """The next engine declares these inputs as required (the client caches capabilities)."""
    env.fakes["experiment_design"].capabilities.required_input_schemas = schemas
    env.harness.app.state.engines.get("experiment_design")._capabilities = None


async def _publish(env):
    await env.settle_charter()
    (engine_run_id,) = env.fakes["hypothesis"].states
    await env.fakes["hypothesis"].publish(engine_run_id)


async def _outcome_rows(env):
    return await env.rows(PiConsultation, PiConsultation.kind == "stage_outcome")


async def _gap_signals(env):
    async with env.harness.factory() as db:
        rows = list(await db.scalars(select(RunArtifact).where(RunArtifact.is_primary)))
    return [
        s
        for row in rows
        for s in (row.artifact_metadata or {}).get("signals") or []
        if s["kind"] == SignalKind.stage_gap.value
    ]


async def _run(env):
    async with env.harness.factory() as db:
        return await db.get(ResearchRun, env.run_id)


async def test_a_researcher_is_told_what_is_missing_and_the_pi_is_not_asked(tmp_path):
    async with pi_env(tmp_path, "light", scripted=False) as env:
        _require(env, [LOCK])
        await _publish(env)
        assert await _outcome_rows(env) == [] and env.pi.of_kind("stage_outcome") == []
        (gap,) = await _gap_signals(env)
        assert LOCK in gap["detail"] and gap["refs"]["object"] == "next_stage_input"
        told = [
            e.payload
            for e in await env.events("attention.required")
            if e.payload.get("reason") == "next_stage_input_missing"
        ]
        assert told and told[-1]["missing"] == [LOCK] and LOCK in told[-1]["text"]
        assert (await _run(env)).status == "awaiting_review"


async def test_an_automatic_run_records_the_policy_and_ends_completed(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        _require(env, [LOCK])
        await _publish(env)
        assert await _outcome_rows(env) == [] and env.pi.of_kind("stage_outcome") == []
        assert len(await _gap_signals(env)) == 1
        (decision,) = [
            e.payload
            for e in await env.events("decision.recorded")
            if e.payload.get("policy") == "missing_next_stage_input"
        ]
        assert decision["missing"] == [LOCK] and LOCK in decision["gap"]
        run = await _run(env)
        assert run.status == "completed" and run.finished_at is not None


async def test_with_every_input_present_the_pi_is_asked_as_before(tmp_path):
    # positive control: the same flow without the missing input reaches the PI
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await _publish(env)
        assert next_outcome(env).kind == "stage_outcome"
        assert len(await _outcome_rows(env)) == 1 and await _gap_signals(env) == []
        assert (await _run(env)).status != "completed"
