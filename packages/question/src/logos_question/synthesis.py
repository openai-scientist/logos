"""Group grounded research findings by claim and study."""

from collections.abc import Sequence
from typing import Any, Literal

from logos_data.reads import quoted
from logos_data.record import StudyRecord
from logos_question import cards, evidence_comparison, hypothesis_candidates, review
from logos_question.literature import screening
from logos_question.objects import (
    Bearing,
    EvidenceFinding,
    FoundPaper,
    Gap,
    SearchRun,
    StudyGroup,
)


def gaps(record: StudyRecord) -> list[Gap]:
    items = list(record.items(Gap))
    replaced = {item.replaces for item in items if item.replaces}
    return [item for item in items if item.id not in replaced]


def group_reports(
    record: StudyRecord,
    *,
    reports: list[str],
    reason: str,
    by: str,
) -> StudyGroup:
    ids = sorted(set(reports))
    if len(ids) < 2 or set(ids) - review.found(record).keys():
        raise ValueError("Identify two or more reports held in this review.")
    joined = [g for g in current_groups(record) if set(ids).intersection(g.reports)]
    ids = sorted({*ids, *(r for g in joined for r in g.reports)})
    if len(joined) == 1 and joined[0].reports == ids:
        return joined[0]
    return record.append(
        StudyGroup(reports=ids, reason=reason, by=by, based_on=[g.id for g in joined])
    )


def current_groups(record: StudyRecord) -> list[StudyGroup]:
    """The groups as they stand: one that a report was added to is replaced by the larger one."""
    groups = list(record.items(StudyGroup))
    replaced = {b for g in groups for b in g.based_on}
    return [g for g in groups if g.id not in replaced]


def add_finding(record: StudyRecord, **fields: Any) -> EvidenceFinding:
    card = next((c for c in cards.citable(record) if c.id == fields["card"]), None)
    if card is None:
        raise ValueError("A matrix row needs a kept citation with a checked passage.")
    basis = [card.id]
    paper = review.found(record).get(card.paper)
    if paper is not None and card.evidence_depth in {"abstract", "full_text"}:
        text, version = source_text_and_version(record, paper, card.evidence_depth)
        if version and quoted(card.quote, text):
            fields.update(
                passage=card.quote, evidence_depth=card.evidence_depth, source_version=version
            )
            basis.append(version)
    return _save_finding(record, EvidenceFinding(**fields, based_on=basis))


def _save_finding(record: StudyRecord, finding: EvidenceFinding) -> EvidenceFinding:
    for item in record.items(EvidenceFinding):
        if item.id == finding.id:
            return item
    return record.append(finding)


def source_text_and_version(record: StudyRecord, paper: FoundPaper, depth: str) -> tuple[str, str]:
    if depth == "full_text":
        full = review.full_texts(record).get(paper.id)
        return (full.text, full.id) if full else ("", "")
    for search in record.items(SearchRun):
        if any(p.id == paper.id and p.abstract == paper.abstract for p in search.records):
            return paper.abstract, search.id
    return "", ""


def extract(
    record: StudyRecord,
    *,
    paper_id: str,
    quote: str,
    depth: Literal["abstract", "full_text"],
    bears_on: Sequence[Bearing] = (),
    stance: str = "",
    **fields: Any,
) -> EvidenceFinding:
    """Check a passage and save a finding while reading the paper. ``bears_on``: what its results
    show for the candidate answers it speaks to, each with the passage."""
    protocol = review.protocol(record)
    paper = review.found(record).get(paper_id)
    if protocol is None or not protocol.staged or paper is None:
        raise ValueError("Name a report in the corpus with a staged review protocol.")
    decisions = screening.decisions(record, protocol.id)
    eligible = screening.eligible_depth(protocol, decisions, paper_id)
    if paper.retracted or eligible is None or (depth == "full_text" and eligible != "full_text"):
        raise ValueError(f"{paper_id} needs an eligible {depth} screening decision.")
    text, source_version = source_text_and_version(record, paper, depth)
    if not source_version or not quoted(quote, text):
        raise ValueError(f"Copy a passage from the {depth} of {paper_id} word for word.")
    _checked_bearings(record, paper_id, text, bears_on)
    draft = EvidenceFinding(
        **fields, card="", passage=quote, evidence_depth=depth, source_version=source_version,
        bears_on=list(bears_on),
    )  # fmt: skip
    source = next((card for card in cards.citable(record) if card.paper == paper_id), None)
    if source is None:
        selection = decisions[(paper_id, eligible)]
        criterion = screening.criteria(protocol)[selection.criterion]
        source = review.screen(
            record,
            cards.card(
                paper, included=True, reason=selection.reason, by=draft.by, quote=quote, text=text,
                criterion=criterion, evidence_depth=depth, stance=stance,
            ),
        )  # fmt: skip
    finding = EvidenceFinding(
        **draft.model_dump(exclude={"id", "card", "based_on"}),
        card=source.id,
        based_on=[source.id, source_version],
    )
    return _save_finding(record, finding)


def _checked_bearings(
    record: StudyRecord, paper_id: str, text: str, bears_on: Sequence[Bearing]
) -> None:
    current = {c["id"]: c for c in hypothesis_candidates.view(record) if c["current"]}
    for b in bears_on:
        if b.candidate not in current:
            raise ValueError(
                f"{b.candidate} is not a current candidate answer: name one of {sorted(current)}"
                if current
                else "no candidate answer is drafted yet: leave bears_on empty; the paper's "
                "findings and stance carry what it shows"
            )
        if b.direction != "not_tested" and not (b.quote.strip() and quoted(b.quote, text)):
            raise ValueError(
                f"Copy the passage of {paper_id} that gives its result on {b.candidate} word for "
                "word, or say not_tested when it reports none."
            )


def matrix(record: StudyRecord) -> dict[str, Any]:
    sources = {c.id: c for c in cards.citable(record)}
    appraisal = review.appraisals(record)
    groups = {report: group.id for group in record.items(StudyGroup) for report in group.reports}
    by_claim: dict[str, dict[str, list[dict]]] = {}
    stale = []
    for item in record.items(EvidenceFinding):
        card = sources.get(item.card)
        if card is None:
            stale.append(item.id)
            continue
        study = evidence_comparison.study_id(card, groups)
        claim = by_claim.setdefault(item.claim, {})
        judged = appraisal.get(item.card)
        claim.setdefault(study, []).append(
            {
                **item.model_dump(mode="json"),
                "report": card.paper or card.id,
                "citation": {
                    "title": card.title,
                    "doi": card.doi,
                    "quote": item.passage or card.quote,
                    "depth": item.evidence_depth or card.evidence_depth,
                    "source_version": item.source_version or None,
                },
                "appraisal": judged.model_dump(mode="json") if judged else None,
            }
        )
    return {
        "claims": [
            {
                "claim": claim,
                "study_count": len(studies),
                "studies": [{"study_id": key, "findings": rows} for key, rows in studies.items()],
            }
            for claim, studies in by_claim.items()
        ],
        "stale_findings": stale,
        **evidence_comparison.view(record),
    }


def papers_of_questions(
    record: StudyRecord, questions: Sequence[Any]
) -> tuple[dict[str, list[str]], list[str]]:
    """The kept studies each open question takes in (its refs, its candidates' refs, a paper's
    results said of one of its candidates), and the kept studies none of them takes in: where a
    paper may open or change a direction. Said, never owed."""
    findings = {f.id: f for f in record.items(EvidenceFinding)}
    kept = [c.id for c in cards.current(record) if c.included]
    by: dict[str, list[str]] = {}
    for q in questions:
        current = [c for c in hypothesis_candidates.view(record, q.id) if c["current"]]
        refs = {*q.refs, *(r for c in current for r in c["refs"])}
        ids = {c["id"] for c in current}
        refs |= {f.card for f in findings.values() if {b.candidate for b in f.bears_on} & ids}
        refs |= {findings[r].card for r in refs if r in findings}
        by[q.id] = [c for c in kept if c in refs]
    taken = {c for papers in by.values() for c in papers}
    return by, [c for c in kept if c not in taken]


def gap_news(record: StudyRecord, gap: Gap) -> str:
    """What the review gained after the gap was written: whether it changes the gap is a judgement,
    so it is said, never a reason the gap no longer stands."""
    if gap.justification is None:
        return ""
    seen, rules = set(gap.corpus), review.protocol(record)
    added = [
        c.id
        for c in cards.current(record)
        if c.included and c.id not in seen and not seen & set(c.based_on)
    ]
    if rules is not None and rules.id not in seen:
        added.append("new criteria")
    if not added:
        return ""
    return (
        f"written before {', '.join(added)}: write it again with replaces if one of these "
        "changes it"
    )


def gap_issues(record: StudyRecord, gap: Gap) -> list[str]:
    checks = cards.gap_problems(gap, record)
    if gap.justification is None:
        return checks
    cited = {c.id for c in cards.citable(record)}
    current = matrix(record)
    cited.update(
        row["id"]
        for claim in current["claims"]
        for study in claim["studies"]
        for row in study["findings"]
    )
    sources = {*gap.justification.established_by, *gap.justification.supporting_evidence}
    if sources - cited:
        checks.append("The gap justification cites evidence that is missing or no longer eligible.")
    if gap.replaces and gap.replaces not in {item.id for item in record.items(Gap)}:
        checks.append("The gap it replaces is not part of this research record.")
    return checks
