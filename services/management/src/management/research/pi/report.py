"""The closing report: render it as Markdown and store it as two run artifacts."""

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from uuid import uuid4

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, PI_REPORT, PIReport
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from sqlalchemy import func, select

from management.research.models import RunArtifact, StageRun
from management.research.seal import latest_artifact

REPORT_MARKDOWN = "report.md"
DESIGN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
PLAN_SCHEMA = HANDOFF_SCHEMAS[AnalysisPlan]
#: Shown for a record whose hypothesis the plan does not label, or when the plan cannot be read.
LABEL_UNKNOWN = "not known"
_FLAG_WORDS = {
    "not_robust": "another reasonable analysis reaches a different answer",
    "bad_diagnostic": "a model diagnostic is bad",
    "no_sesoi": "the plan set no margin",
    "fallback_used": "a declared fallback was used",
    "negative_control_associated": "the negative control outcome is associated with the exposure",
    "permutation_disagrees": "the permutation p value and the model p value disagree",
    "adjustment_dependent": "the answer changes with the variables adjusted for",
    "adjustment_flips": (
        "a comparison set places the effect elsewhere against the margin than the planned set"
    ),
    "scales_disagree": "the answer about the size depends on the scale the margin is read on",
    "line_poor": "one slope does not describe how the outcome changes along the exposure",
}


def _source(source) -> str:
    label = f"{source.kind}:{source.id}"
    return f'{label} "{source.quote}"' if source.quote else label


def _claim_line(claim) -> str:
    sources = ", ".join(_source(s) for s in claim.sources)
    grade = f" Grade {claim.grade}." if claim.grade else ""
    cited = f" Sources: {sources}." if sources else ""
    ledger = ""
    if claim.e_product is not None:
        ledger = f" Evidence product {claim.e_product:.3g}" + (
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


def _label(record, labels: Mapping[str, str]) -> str:
    """The label the plan gave the record's hypothesis. A fork or a candidate is exploratory
    whatever the plan says. `record.confirmatory` is not the label: it says only that the record
    is a main program."""
    if record.role == "exploratory":
        return "exploratory"
    return next((labels[h] for h in record.hypothesis_ids if h in labels), LABEL_UNKNOWN)


def _how_to_read(report: PIReport) -> list[str]:
    """One plain line for each of the e-value, the e-BH decision and the grade, for the ones the
    report shows."""
    lines = []
    if any(c.e_product is not None for c in report.claims):
        lines.append(
            "- Evidence product: the product of betting e-values, each a measure of evidence "
            "against no effect. Evidence from separate rounds multiplies, and a product that "
            "reaches 1 divided by alpha counts as promoted."
        )
    if any(c.e_bh_groups is not None for c in report.claims):
        lines.append(
            "- e-BH: a check across all claim groups that limits the share of false discoveries. "
            "It is evidence, not a verdict."
        )
    if any(c.grade for c in report.claims) or report.records:
        lines.append(
            "- Grade: A is the strongest and D the weakest. A claim takes the weakest grade of "
            "the records it cites."
        )
    return [] if not lines else ["## How to read this report", "", *lines, ""]


def render_report(report: PIReport, labels: Mapping[str, str] | None = None) -> str:
    """Markdown of `report`. Every number and grade printed is a field of the report. `labels`
    maps a hypothesis id to the label of the locked plan."""
    labels = labels or {}
    lines = [
        report.text.strip()
        if report.summary_available
        else "PI summary not available (it did not pass the source check).",
        "",
        "## Facts from the records",
        "",
        "- Papers included by the literature review: "
        + ("not known" if report.literature_included is None else str(report.literature_included)),
        "- Columns whose order with the exposure the plan leaves unconfirmed: "
        + (", ".join(report.open_orders) or "none"),
        "",
    ]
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
            "| Record | Analysis | Verdict | Grade | Plan label | Flags | Deviations |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {_cell(r.record_id)} | {_cell(r.analysis_id)} | {_cell(r.verdict)} | "
            f"{_cell(r.grade)} | {_cell(_label(r, labels))} | "
            f"{_cell('; '.join(_FLAG_WORDS.get(f, f) for f in r.flags))} | "
            f"{_cell('; '.join(r.deviations))} |"
            for r in report.records
        ]
        lines.append("")
    lines += _how_to_read(report)
    if report.attempts or report.job_attempts or report.failed_job_attempts:
        lines += ["## Attempts", ""]
        lines += [
            f"- {a.hypothesis_id}: {a.analyses} analyses, {a.not_tested} not tested"
            for a in report.attempts
        ]
        lines.append(f"- Jobs: {report.job_attempts} attempts, {report.failed_job_attempts} failed")
        lines.append("")
    if report.next_research:
        # A ranking gives every proposal a reason line, so a list without one was not ranked.
        ranked = any(p.reason for p in report.next_research)
        order = (
            "the PI put them in order."
            if ranked
            else "the PI did not rank the list, so it is in the order code built."
        )
        lines += [
            "## Next research",
            "",
            f"Code built these proposals from the run's results; {order} They are proposals: you "
            "pick the next question.",
            "",
        ]
        lines += [
            f"- {_cell(p.text)} (from {_cell(p.source)})"
            + (f" PI: {_cell(p.reason)}" if p.reason else "")
            for p in report.next_research
        ]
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


async def plan_labels(db, app_state, run) -> dict[str, str]:
    """The label of each hypothesis in the newest accepted plan of the run, by hypothesis id. Empty
    when the plan is missing or unreadable: the report then says the label is not known."""
    design = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.engine_key == DESIGN_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = await latest_artifact(db, design, PLAN_SCHEMA) if design is not None else None
    if artifact is None:
        return {}
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        plan = AnalysisPlan.model_validate_json(body)
        return {h["id"]: h["label"] for h in plan.hypotheses if h.get("label")}
    except (ValueError, KeyError, TypeError, OSError):
        return {}


async def store_report(db, app_state, run, stage_run, report: PIReport) -> None:
    """Store `pi.report/v1` and `report.md` on the stage run of the close consultation."""
    store = app_state.file_store
    labels = await plan_labels(db, app_state, run)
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
        (None, REPORT_MARKDOWN, "text/markdown", render_report(report, labels).encode()),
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
