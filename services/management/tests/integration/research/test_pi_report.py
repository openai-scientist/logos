"""The closing report: the close sees every artifact and the report is stored as run artifacts."""

import hashlib
import json
from uuid import uuid4

import pytest
from logos_contract import PI_REPORT, PIReport
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from sqlalchemy import select

from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.pi.context import artifact_catalogue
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


async def test_a_stage_run_closed_again_keeps_both_reports(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        close = await _reach_close(env)
        report = _report(close.platform_run_id)
        await env.pi.respond(close, decided(close, {"action": "report"}, report=report))
        [first] = [a for a in await _artifacts(env) if a.schema_id == PI_REPORT]
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, first.run_id)
            stage_run = await db.get(StageRun, first.stage_run_id)
            await store_report(
                db, env.harness.app.state, run, stage_run, PIReport.model_validate(report)
            )
            await db.commit()
        versions = sorted(a.version for a in await _artifacts(env) if a.schema_id == PI_REPORT)
        assert versions == [1, 2]


async def test_a_later_close_lists_the_stored_report_but_not_its_markdown(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        close = await _reach_close(env)
        report = _report(close.platform_run_id)
        await env.pi.respond(close, decided(close, {"action": "report"}, report=report))
        [stored] = [a for a in await _artifacts(env) if a.schema_id == PI_REPORT]
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, stored.run_id)
            stage_run = await db.get(StageRun, stored.stage_run_id)
            catalogue = await artifact_catalogue(db, env.harness.app.state, run, stage_run, "close")
        listed = {a.artifact_id for a in catalogue}
        assert str(stored.id) in listed
        markdown = [a for a in await _artifacts(env) if a.filename == "report.md"]
        assert markdown and str(markdown[0].id) not in listed


async def test_close_without_a_report_stores_no_artifact(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        close = await _reach_close(env)
        before = len(await _artifacts(env))
        await env.pi.respond(close, decided(close, {"action": "report"}, brief="Done."))
        assert (await env.consultation(close)).status == "applied"
        after = await _artifacts(env)
        assert len(after) == before
        assert not [a for a in after if a.schema_id == PI_REPORT or a.filename == "report.md"]


async def test_the_close_consultation_lists_artifacts_of_every_stage(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        outcome = next_outcome(env)
        await env.pi.respond(
            outcome,
            decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}),
        )
        second = next_outcome(env)
        assert (await env.send_back(second)).status_code == 200
        redo = next_outcome(env)
        await env.pi.respond(
            redo, decided(redo, {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}})
        )
        last = next_outcome(env)
        async with env.harness.factory() as db:
            earlier = await db.scalar(
                select(StageRun).where(
                    StageRun.research_run_id == env.run_id, StageRun.stage_key == "hypothesis"
                )
            )
            db.add(
                RunArtifact(
                    run_id=env.run_id,
                    stage_run_id=earlier.id,
                    schema_id="evidence.records/v1",
                    version=1,
                    is_primary=False,
                    kind="other",
                    filename="records.json",
                    content_type="application/json",
                    storage_key=f"test/{uuid4()}",
                    size_bytes=2,
                    sha256="0" * 64,
                )
            )
            await db.commit()
        await env.pi.respond(last, decided(last, {"action": "accept"}))
        close = env.pi.of_kind("close")[0]
        rows = await _artifacts(env)
        listed = {a.artifact_id for a in close.artifacts}
        assert {str(a.id) for a in rows} == listed
        assert {a.stage_key for a in close.artifacts} >= {"hypothesis", "experiment_design"}


def test_report_md_puts_an_unsourced_claim_under_unsourced():
    report = PIReport.model_validate(_report("run-1"))
    markdown = render_report(report)
    claims, unsourced = markdown.split("## Unsourced")
    assert "A beats B." in claims and "The gain may come from the data." not in claims
    assert "The gain may come from the data." in unsourced
    assert "result:R1" in claims and "Grade B" in claims


def test_report_md_states_the_e_bh_decision_as_evidence_beside_the_product():
    data = _report("run-1")
    data["claims"][0] |= {
        "e_product": 40.0,
        "promoted": True,
        "e_bh_discovery": True,
        "e_bh_groups": 3,
        "e_bh_alpha": 0.05,
    }
    markdown = render_report(PIReport.model_validate(data))
    assert "E-value product 40, promoted." in markdown
    assert "e-BH over 3 claim groups at alpha 0.05: discovery" in markdown
    assert "evidence, not a verdict" in markdown
    plain = render_report(PIReport.model_validate(_report("run-1")))
    assert "e-BH" not in plain


def test_report_md_prints_only_numbers_of_the_report_json():
    report = PIReport.model_validate(_report("run-1"))
    markdown = render_report(report)
    assert "| R1 | A1 | supported | B | not known |  | sample cut to 80 |" in markdown
    assert "H1: 2 analyses, 1 not tested" in markdown
    assert "Jobs: 3 attempts, 1 failed" in markdown
    empty = render_report(PIReport.model_validate(_report("run-1", claims=[], records=[])))
    assert "## Unsourced" not in empty and "## Evidence" not in empty


def test_report_md_prints_the_plan_label_not_whether_the_record_is_a_main_program():
    report = PIReport.model_validate(_report("run-1"))
    assert report.records[0].confirmatory is True
    labelled = render_report(report, {"H1": "exploratory"})
    assert "| R1 | A1 | supported | B | exploratory |  | sample cut to 80 |" in labelled
    assert "| yes |" not in labelled and "Confirmatory" not in labelled
    confirmed = render_report(report, {"H1": "confirmatory"})
    assert "| B | confirmatory |" in confirmed


def test_report_md_calls_a_fork_exploratory_whatever_the_plan_says():
    data = _report("run-1")
    data["records"][0] |= {"role": "exploratory", "confirmatory": False}
    assert "| B | exploratory |" in render_report(
        PIReport.model_validate(data), {"H1": "confirmatory"}
    )


def test_report_md_shows_the_flags_of_a_record_in_words():
    data = _report("run-1")
    data["records"][0] |= {"flags": ["not_robust", "adjustment_dependent"]}
    markdown = render_report(PIReport.model_validate(data))
    assert "another reasonable analysis reaches a different answer; the answer changes" in markdown
    assert "adjustment_dependent" not in markdown


def test_report_md_words_adjustment_flips_by_the_place_against_the_margin():
    data = _report("run-1")
    data["records"][0] |= {"flags": ["adjustment_flips"]}
    markdown = render_report(PIReport.model_validate(data))
    assert "places the effect elsewhere against the margin than the planned set" in markdown
    assert "lies outside the interval of the planned set" not in markdown


def test_report_md_gives_one_plain_line_to_e_value_e_bh_and_grade():
    data = _report("run-1")
    data["claims"][0] |= {"e_product": 40.0, "e_bh_groups": 3, "e_bh_alpha": 0.05}
    markdown = render_report(PIReport.model_validate(data))
    section = markdown.split("## How to read this report")[1].split("## Attempts")[0]
    assert len([line for line in section.splitlines() if line.startswith("- ")]) == 3
    assert "- E-value:" in section and "- e-BH:" in section and "- Grade:" in section
    bare = render_report(PIReport.model_validate(_report("run-1", claims=[], records=[])))
    assert "How to read" not in bare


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
