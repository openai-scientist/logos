"""The closing report: render it as Markdown and store it as two run artifacts."""

import hashlib
import json
from collections.abc import AsyncIterator
from uuid import uuid4

from logos_contract import PI_REPORT, PIReport
from sqlalchemy import func, select

from management.research.models import RunArtifact

REPORT_MARKDOWN = "report.md"


def _source(source) -> str:
    label = f"{source.kind}:{source.id}"
    return f'{label} "{source.quote}"' if source.quote else label


def _claim_line(claim) -> str:
    sources = ", ".join(_source(s) for s in claim.sources)
    grade = f" Grade {claim.grade}." if claim.grade else ""
    cited = f" Sources: {sources}." if sources else ""
    ledger = ""
    if claim.e_product is not None:
        ledger = f" E-value product {claim.e_product:.3g}" + (
            ", promoted." if claim.promoted else ", not promoted."
        )
        if claim.e_bh_groups is not None:
            ledger += (
                f" e-BH over {claim.e_bh_groups} claim groups at alpha {claim.e_bh_alpha:g}: "
                + ("discovery" if claim.e_bh_discovery else "no discovery")
                + " (it controls the false discovery rate across the groups, with no independence"
                " assumption; it is evidence, not a verdict)."
            )
    return f"- [{claim.claim_id}] ({claim.kind}) {claim.text}{cited}{grade}{ledger}"


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_report(report: PIReport) -> str:
    """Markdown of `report`. Every number and grade printed is a field of the report."""
    lines = [report.text.strip(), ""]
    sourced = [c for c in report.claims if c.status == "sourced"]
    unsourced = [c for c in report.claims if c.status != "sourced"]
    if sourced:
        lines += ["## Claims", "", *(_claim_line(c) for c in sourced), ""]
    if unsourced:
        lines += [
            "## Unsourced",
            "",
            "These claims cite no record, card or assumption.",
            "",
            *(_claim_line(c) for c in unsourced),
            "",
        ]
    if report.records:
        lines += [
            "## Evidence",
            "",
            "| Record | Analysis | Verdict | Grade | Confirmatory | Deviations |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {_cell(r.record_id)} | {_cell(r.analysis_id)} | {_cell(r.verdict)} | "
            f"{_cell(r.grade)} | {'yes' if r.confirmatory else 'no'} | "
            f"{_cell('; '.join(r.deviations))} |"
            for r in report.records
        ]
        lines.append("")
    if report.attempts or report.job_attempts or report.failed_job_attempts:
        lines += ["## Attempts", ""]
        lines += [
            f"- {a.hypothesis_id}: {a.analyses} analyses, {a.not_tested} not tested"
            for a in report.attempts
        ]
        lines.append(f"- Jobs: {report.job_attempts} attempts, {report.failed_job_attempts} failed")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


async def _put(store, key: str, payload: bytes):
    async def chunks() -> AsyncIterator[bytes]:
        yield payload

    stored = await store.put(key, chunks())
    if stored.sha256.lower() != hashlib.sha256(payload).hexdigest():
        await store.delete(key)
        raise ValueError("The stored report does not match its hash")
    return stored


async def store_report(db, app_state, run, stage_run, report: PIReport) -> None:
    """Store `pi.report/v1` and `report.md` on the stage run of the close consultation."""
    store = app_state.file_store
    # A stage run closed again (a reopened run) keeps every earlier report.
    version = 1 + (
        await db.scalar(
            select(func.max(RunArtifact.version)).where(
                RunArtifact.stage_run_id == stage_run.id, RunArtifact.schema_id == PI_REPORT
            )
        )
        or 0
    )
    files = (
        (
            PI_REPORT,
            "report.json",
            "application/json",
            json.dumps(report.model_dump(mode="json", by_alias=True), ensure_ascii=False).encode(),
        ),
        (None, REPORT_MARKDOWN, "text/markdown", render_report(report).encode()),
    )
    for schema_id, filename, content_type, payload in files:
        key = f"runs/{run.id}/stages/{stage_run.id}/{uuid4().hex}/{filename}"
        stored = await _put(store, key, payload)
        db.add(
            RunArtifact(
                run_id=run.id,
                stage_run_id=stage_run.id,
                schema_id=schema_id,
                version=version if schema_id else None,
                is_primary=False,
                kind="other",
                filename=filename,
                content_type=content_type,
                storage_key=key,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
            )
        )
    await db.flush()
