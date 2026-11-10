"""The artifact catalogue of a mid-run consultation lists every evidence records artifact."""

from uuid import uuid4

import pytest
from logos_contract import EVIDENCE_RECORDS, HANDOFF_SCHEMAS, HypothesisSet
from logos_contract.artifacts import PROJECT_VIEWS
from sqlalchemy import select

from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.pi.context import artifact_catalogue
from tests.helpers.pi_env import decided, next_outcome, pi_env

pytestmark = pytest.mark.slow


def _artifact(env, stage_run_id, schema_id: str, filename: str) -> RunArtifact:
    return RunArtifact(
        run_id=env.run_id,
        stage_run_id=stage_run_id,
        schema_id=schema_id,
        version=1,
        is_primary=False,
        kind="other",
        filename=filename,
        content_type="application/json",
        storage_key=f"test/{uuid4()}",
        size_bytes=2,
        sha256="0" * 64,
    )


async def test_a_consultation_lists_the_records_artifacts_of_earlier_stage_runs(tmp_path):
    """The e-value ledger needs every run's records to know who used a set of rows first, so a
    mid-run catalogue lists them; other secondary artifacts of an earlier run stay out."""
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(
            outcome,
            decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}),
        )
        next_outcome(env)
        async with env.harness.factory() as db:
            earlier = await db.scalar(
                select(StageRun).where(
                    StageRun.research_run_id == env.run_id, StageRun.stage_key == "hypothesis"
                )
            )
            current = await db.scalar(
                select(StageRun).where(
                    StageRun.research_run_id == env.run_id,
                    StageRun.stage_key == "experiment_design",
                )
            )
            records = _artifact(env, earlier.id, EVIDENCE_RECORDS, "records.json")
            other = _artifact(env, earlier.id, "other.secondary/v1", "other.json")
            handoff = _artifact(env, earlier.id, HANDOFF_SCHEMAS[HypothesisSet], "set.json")
            views = _artifact(env, earlier.id, PROJECT_VIEWS, "views.json")
            db.add_all([records, other, handoff, views])
            await db.commit()
            run = await db.get(ResearchRun, env.run_id)
            mid_run = await artifact_catalogue(db, env.harness.app.state, run, current)
            at_close = await artifact_catalogue(db, env.harness.app.state, run, current, "close")
        listed = {a.artifact_id for a in mid_run}
        assert str(records.id) in listed  # positive control: the filter still drops the other
        assert {str(handoff.id), str(views.id)} <= listed  # the PI's facts come from these
        assert str(other.id) not in listed
        assert str(other.id) in {a.artifact_id for a in at_close}
