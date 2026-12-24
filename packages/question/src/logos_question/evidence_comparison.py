"""Compare current findings across independent studies without equalizing their claims."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from logos_data.record import StudyRecord
from logos_question import cards
from logos_question.objects import EvidenceComparison, EvidenceFinding, SourceCard, StudyGroup

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
FINDING_ID = re.compile(r"(?<![\w~-])evidencefinding-[0-9a-f]{16}(?![\w~-])")


class ComparisonInput(BaseModel):
    """The common focus, observed relationship, and limits, as the assistant judged them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    focus: Text
    findings: list[Identifier] = Field(
        min_length=2,
        max_length=100,
        description="Exact evidencefinding IDs returned by extraction, one ID per entry.",
    )
    relationship: Literal[
        "agreement", "different_results", "different_designs", "insufficient_overlap"
    ]
    differences: Text
    limits: Text
    next_step: Text


def _basis(
    record: StudyRecord,
) -> tuple[dict[str, EvidenceFinding], dict[str, SourceCard], dict[str, str]]:
    sources = {item.id: item for item in cards.citable(record)}
    findings = {
        item.id: item for item in record.items(EvidenceFinding) if isinstance(item, EvidenceFinding)
    }
    superseded = {ref for item in findings.values() for ref in item.based_on if ref in findings}
    eligible = {
        key: item
        for key, item in findings.items()
        if key not in superseded and item.card in sources
    }
    groups = {
        report: group.id
        for group in record.items(StudyGroup)
        if isinstance(group, StudyGroup)
        for report in group.reports
    }
    return eligible, sources, groups


def study_id(source: SourceCard, groups: dict[str, str]) -> str:
    if source.paper in groups:
        return groups[source.paper]
    if source.doi:
        doi = source.doi.strip().casefold()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            doi = doi.removeprefix(prefix)
        if doi:
            return f"doi:{doi}"
    return source.paper or source.id


def _problems(
    refs: list[str],
    findings: dict[str, EvidenceFinding],
    sources: dict[str, SourceCard],
    groups: dict[str, str],
) -> list[str]:
    if len(refs) < 2 or len(set(refs)) != len(refs):
        return ["A comparison needs at least two distinct findings."]
    if missing := sorted(set(refs) - findings.keys()):
        available = ", ".join(list(findings)[:12]) or "none"
        return [
            f"Use exact finding IDs without extra text. Unrecognized: {missing}; "
            f"current eligible IDs: {available}."
        ]
    studies = {study_id(sources[findings[ref].card], groups) for ref in refs}
    if len(studies) < 2:
        return ["A comparison needs findings from at least two independent studies."]
    return []


def _finding_id(reference: str) -> str:
    """Allow a label around a single explicit citation to a finding."""
    candidates = FINDING_ID.findall(reference)
    return candidates[0] if len(candidates) == 1 else reference


def record_comparison(
    record: StudyRecord,
    input: ComparisonInput,
    *,
    by: str,
) -> EvidenceComparison:
    """Save a comparison with current sources; repeat submissions reuse its record."""
    findings, sources, groups = _basis(record)
    ids = [_finding_id(reference) for reference in input.findings]
    if problems := _problems(ids, findings, sources, groups):
        raise ValueError("; ".join(problems))
    if not by.strip():
        raise ValueError("Identify who made the evidence comparison.")
    payload = {**input.model_dump(), "findings": ids}
    for item in record.items(EvidenceComparison):
        if (
            isinstance(item, EvidenceComparison)
            and item.model_dump(include=set(payload)) == payload
        ):
            return item
    provenance = []
    for ref in ids:
        finding = findings[ref]
        source = sources[finding.card]
        provenance.extend([finding.id, source.id, *finding.based_on])
        if source.paper in groups:
            provenance.append(groups[source.paper])
    comparison = EvidenceComparison(
        **payload,
        by=by.strip(),
        based_on=list(dict.fromkeys(provenance)),
    )
    record.append(comparison)
    return comparison


def view(record: StudyRecord) -> dict[str, Any]:
    """Keep comparisons with stale findings or withdrawn citations in the historical record."""
    findings, sources, groups = _basis(record)
    active = []
    stale = []
    for item in record.items(EvidenceComparison):
        if not isinstance(item, EvidenceComparison):
            continue
        if _problems(item.findings, findings, sources, groups):
            stale.append(item.id)
        else:
            active.append(item.model_dump(mode="json"))
    return {"comparisons": active, "stale_comparisons": stale}
