"""The closing report: the PI's text and checked claims, with every number filled by code."""

from logos_contract import AttemptCount, Claim, PIReport, ReportRecord
from pydantic import ValidationError

from logos_oversight.ledger import claim_entry
from logos_oversight.workspace import Workspace

#: Worst last: the weakest grade of a claim's records is the one furthest along.
GRADES = "ABCD"


async def build_report(
    platform_run_id: str, text: str, claims: list[Claim], ws: Workspace, stage_key: str | None
):
    """Fill grade and status of each claim, and the evidence table and counts of the latest
    records, from the stored records. Nothing here comes from model text but the claims' words."""
    docs, unreadable = await ws.all_evidence_records()
    stored = {
        str(r["record_id"]): r
        for doc in docs
        for r in doc.get("records") or []
        if isinstance(r, dict) and r.get("record_id")
    }
    every = list(stored.values())
    filled = []
    for claim in claims:
        entry = claim_entry(
            [s.id for s in claim.sources if s.kind == "result"],
            every,
            ws.alpha,
            unreadable,
        )
        ledger = {
            "e_product": entry and entry.product,
            "promoted": bool(entry and entry.promoted),
            "e_bh_discovery": bool(entry and entry.e_bh_discovery),
            "e_bh_groups": entry and entry.groups,
            "e_bh_alpha": entry and entry.alpha,
        }
        filled.append(_fill(claim, stored).model_copy(update=ledger))
    latest = await ws.evidence_records(stage_key) or {}
    records = _rows(latest.get("records"))
    attempts = [a for a in latest.get("attempts") or [] if isinstance(a, dict)]
    return PIReport(
        platform_run_id=platform_run_id,
        text=text,
        claims=filled,
        records=records,
        attempts=_counts(records),
        job_attempts=len(attempts),
        failed_job_attempts=sum(1 for a in attempts if a.get("status") == "failed"),
    )


def _fill(claim: Claim, stored: dict[str, dict]) -> Claim:
    grades = [
        str(stored[s.id].get("grade"))
        for s in claim.sources
        if s.kind == "result" and str(stored[s.id].get("grade")) in GRADES
    ]
    return claim.model_copy(
        update={
            "grade": max(grades, key=GRADES.index) if grades else None,
            # An assumption names what the claim rests on; it does not source it.
            "status": "sourced"
            if any(s.kind in ("result", "ref") for s in claim.sources)
            else "unsourced",
        }
    )


def _rows(raw: object) -> list[ReportRecord]:
    rows = []
    for r in raw if isinstance(raw, list) else []:
        try:
            rows.append(ReportRecord.model_validate(r))
        except ValidationError:
            continue  # a malformed row is not a reason to lose the report
    return rows


def _counts(records: list[ReportRecord]) -> list[AttemptCount]:
    analyses: dict[str, int] = {}
    untested: dict[str, int] = {}
    for r in records:
        for h in r.hypothesis_ids:
            analyses[h] = analyses.get(h, 0) + 1
            untested[h] = untested.get(h, 0) + (r.verdict == "not_tested")
    return [
        AttemptCount(hypothesis_id=h, analyses=n, not_tested=untested[h])
        for h, n in analyses.items()
    ]
