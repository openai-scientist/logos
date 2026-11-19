"""The closing report: the close sees every artifact and the report is stored as run artifacts."""

import hashlib
import json
from uuid import uuid4

import pytest
from logos_contract import PI_REPORT, PIReport
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from sqlalchemy import select

from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.pi.report import render_report, store_report
from tests.helpers.pi_env import decided, next_outcome, pi_env

pytestmark = pytest.mark.slow


def _report(run_id: str, **fields) -> dict:
    return {
        "platform_run_id": run_id,
        "text": "A beats B on the held-out set.",
        "claims": [
            {
                "claim_id": "C1",
                "text": "A beats B.",
                "kind": "empirical",
                "sources": [{"kind": "result", "id": "R1"}],
                "grade": "B",
                "status": "sourced",
            },
            {
                "claim_id": "C2",
                "text": "The gain may come from the data.",
                "kind": "interpretation",
                "status": "unsourced",
            },
        ],
        "records": [
            {
                "record_id": "R1",
                "analysis_id": "A1",
                "hypothesis_ids": ["H1"],
                "role": "primary",
                "verdict": "supported",
                "grade": "B",
                "confirmatory": True,
                "deviations": ["sample cut to 80"],
            }
        ],
        "attempts": [{"hypothesis_id": "H1", "analyses": 2, "not_tested": 1}],
        "job_attempts": 3,
        "failed_job_attempts": 1,
        **fields,
    }


async def _reach_close(env):
    await env.settle_charter()
    outcome = next_outcome(env)
    await env.pi.respond(
        outcome, decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
    )
    last = next_outcome(env)
    await env.pi.respond(last, decided(last, {"action": "accept"}))
    return env.pi.of_kind("close")[0]


async def _artifacts(env):
    return await env.rows(RunArtifact, RunArtifact.run_id == env.run_id)


async def test_close_with_a_report_stores_both_artifacts_and_they_download(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        close = await _reach_close(env)
        report = _report(close.platform_run_id)
        response = await env.pi.respond(close, decided(close, {"action": "report"}, report=report))
        assert response.status_code == 200, response.text
        stored = {a.filename: a for a in await _artifacts(env) if a.filename.startswith("report")}
        assert set(stored) == {"report.json", "report.md"}
        json_artifact, md_artifact = stored["report.json"], stored["report.md"]
        assert json_artifact.schema_id == PI_REPORT and json_artifact.is_primary is False
        assert md_artifact.schema_id is None and md_artifact.content_type == "text/markdown"
        assert json_artifact.stage_run_id == md_artifact.stage_run_id is not None
        base = f"{env.url('/artifacts')}"
        body = await env.client.get(f"{base}/{json_artifact.id}/download")
        assert body.status_code == 200
        assert hashlib.sha256(body.content).hexdigest() == json_artifact.sha256
        assert len(body.content) == json_artifact.size_bytes
        assert PIReport.model_validate(json.loads(body.content)).claims[0].claim_id == "C1"
        markdown = await env.client.get(f"{base}/{md_artifact.id}/download")
        assert markdown.status_code == 200
        assert hashlib.sha256(markdown.content).hexdigest() == md_artifact.sha256
        assert "A beats B on the held-out set." in markdown.text


def test_report_md_prints_only_numbers_of_the_report_json():
    report = PIReport.model_validate(_report("run-1"))
    markdown = render_report(report)
    assert "| R1 | A1 | supported | B | not known |  | sample cut to 80 |" in markdown
    assert "H1: 2 analyses, 1 not tested" in markdown
    assert "Jobs: 3 attempts, 1 failed" in markdown
    empty = render_report(PIReport.model_validate(_report("run-1", claims=[], records=[])))
    assert "## Unsourced" not in empty and "## Evidence" not in empty


async def test_the_stored_report_reads_the_label_from_the_accepted_plan(tmp_path):
    plan = AnalysisPlan(
        id="plan-1",
        version=1,
        hypotheses=[{"id": "H1", "label": "exploratory", "decision_rule": {}}],
    )
    body = plan.model_dump_json(by_alias=True).encode()
    async with pi_env(tmp_path, "auto") as env:
        close = await _reach_close(env)
        report = PIReport.model_validate(_report(close.platform_run_id))
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            design = await db.scalar(
                select(StageRun).where(
                    StageRun.research_run_id == env.run_id,
                    StageRun.engine_key == "experiment_design",
                )
            )
            key = f"test/{uuid4().hex}/plan.json"

            async def chunks():
                yield body

            stored = await env.harness.app.state.file_store.put(key, chunks())
            design.status = "ACCEPTED"
            db.add(
                RunArtifact(
                    run_id=env.run_id,
                    stage_run_id=design.id,
                    schema_id=HANDOFF_SCHEMAS[AnalysisPlan],
                    version=1,
                    is_primary=False,
                    kind="other",
                    filename="plan.json",
                    content_type="application/json",
                    storage_key=key,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                )
            )
            await db.flush()
            await store_report(db, env.harness.app.state, run, design, report)
            await db.commit()
        [md] = [a for a in await _artifacts(env) if a.filename == "report.md"]
        text = b"".join([c async for c in env.harness.app.state.file_store.open(md.storage_key)])
        assert b"| R1 | A1 | supported | B | exploratory |" in text
