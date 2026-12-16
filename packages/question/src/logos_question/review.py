"""The literature review of the stage (phase 2), on the record and counted by code.

- **Protocol first**: the criteria are written before any study is screened, so the screening
  follows them instead of the other way round; changing them later keeps the old version and
  needs a reason.
- **Screening**: every card names the protocol line it applied.
- **Search log and PRISMA flow**: every search is recorded with the papers it found, so each has
  a status (``statuses``: included, excluded or not screened; none is lost when the process
  restarts); the flow (identified, duplicates, screened, not screened, set aside by reason and by
  whom, kept, citable) is counted from the record, never written by a model. How many to screen is
  the agent's judgement: what it leaves unscreened is shown, a limitation, not a refusal.
- **Appraisal**: each kept study has its design, its risk of bias (RoB 2, ROBINS-I words) and
  whether it applies to this data. An agent proposes; a person confirms. A study from another
  setting serves to frame the question and choose rivals, not to lend its numbers.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_data.record import StudyRecord
from logos_question.cards import RETRACTED, document_type
from logos_question.cards import current as current_cards
from logos_question.literature.models import (
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
    title_key,
)
from logos_question.objects import (
    Appraisal,
    Decision,
    ExtractionLimit,
    FoundPaper,
    FullText,
    ProposedSources,
    Protocol,
    ScreeningDecision,
    SearchRun,
    SourceCard,
)

#: The status of a found paper: kept, set aside, or not screened (yet).
INCLUDED, EXCLUDED, NOT_SCREENED = "included", "excluded", "not_screened"
LITERATURE_SCOPE = "literature_scope"


def corpus_basis(record: StudyRecord) -> list[str]:
    from logos_question.literature import screening

    rules = protocol(record)
    return sorted(
        [
            *(item.id for item in record.items(SearchRun)),
            *(
                item.id
                for item in (screening.decisions(record, rules.id).values() if rules else ())
            ),
            *(card.id for card in current_cards(record)),
            *(item.id for item in record.items(ExtractionLimit)),
            *([rules.id] if rules else []),
        ]
    )


def scope_note(record: StudyRecord, *, reason: str, by: str) -> Decision:
    if protocol(record) is None or not reason.strip():
        raise ValueError("Describe the assessed scope and why this corpus cannot support a gap.")
    return record.append(
        Decision(
            stop=LITERATURE_SCOPE,
            subject="literature",
            choice="scope_only",
            reason=reason.strip(),
            by=by,
            based_on=corpus_basis(record),
        )
    )


def scoped(record: StudyRecord) -> Decision | None:
    basis = corpus_basis(record)
    return next(
        (
            item
            for item in reversed(list(record.items(Decision)))
            if item.stop == LITERATURE_SCOPE and item.based_on == basis
        ),
        None,
    )


def protocol(record: StudyRecord) -> Protocol | None:
    found = list(record.items(Protocol))
    return found[-1] if found else None  # type: ignore[return-value]


def write_protocol(
    record: StudyRecord,
    *,
    include: list[str],
    exclude: list[str] | None = None,
    queries: list[str] | None = None,
    by: str,
    reason: str = "",
    kind: str = "",
    kind_why: str = "",
    stopping_rule: str = "",
    staged: bool = False,
) -> Protocol:
    """The protocol, or a new version of it; once a study was screened, a change needs a reason."""
    old = protocol(record)
    made = Protocol(
        include=list(include),
        exclude=list(exclude or []),
        queries=list(queries or []),
        by=by,
        reason=reason.strip(),
        review=kind,  # type: ignore[arg-type]
        review_why=kind_why.strip(),
        stopping_rule=stopping_rule.strip(),
        staged=staged,
        version=1 if old is None else old.version + 1,
        based_on=[] if old is None else [old.id],
    )
    if old is not None and staged:
        revision = {"id", "version", "based_on", "by", "reason"}
        if old.model_dump(exclude=revision) == made.model_dump(exclude=revision):
            return old
    screened = any(record.items(SourceCard)) or any(record.items(ScreeningDecision))
    if old is not None and screened and not reason.strip():
        raise ValueError("studies were screened on the protocol: a change needs a reason")
    return record.append(made)  # type: ignore[return-value]


def screen(record: StudyRecord, card: SourceCard) -> SourceCard:
    """Put a screened card on the record: refused before a protocol, or when its ``criterion`` is
    not a line of the protocol."""
    rules = protocol(record)
    if rules is None:
        raise ValueError("write the protocol's criteria before screening any study")
    lines = [*rules.include, *rules.exclude]
    if card.reason != RETRACTED and card.criterion not in lines:
        raise ValueError(f"name the protocol line the screening applied, one of {lines}")
    if rules.staged and card.included and card.paper:
        from logos_question.literature import screening

        passed = screening.decisions(record, rules.id)
        full = passed.get((card.paper, "full_text"))
        abstract = passed.get((card.paper, "abstract"))
        if rules.review == "systematic" and (full is None or full.outcome == "pending"):
            raise ValueError(
                "A systematic review includes a report after its full text: pass it, or record "
                "the full text unavailable to keep it on its abstract."
            )
        if not (full and full.outcome == "pass") and not (abstract and abstract.outcome == "pass"):
            raise ValueError("Record an eligible abstract or full text before making a kept card.")
        if full is not None and full.outcome == "exclude":
            raise ValueError("The full-text screening excluded this paper.")
    if rules.staged and card.paper:
        card = SourceCard(**card.model_dump(exclude={"id", "protocol_id"}), protocol_id=rules.id)
    # screening a study again replaces its card: the latest screening is the one that counts
    earlier = [c.id for c in current_cards(record) if _same_study(c, card)]
    if earlier:
        fields = card.model_dump(exclude={"id"})
        card = SourceCard(**{**fields, "based_on": sorted({*card.based_on, *earlier})})
    return record.append(card)  # type: ignore[return-value]


def _same_study(one: SourceCard | FoundPaper, other: SourceCard | FoundPaper) -> bool:
    """Two records of one study: the same found paper, the same DOI, or the same title when
    either has no DOI."""
    if isinstance(one, SourceCard) and isinstance(other, SourceCard) and one.paper and other.paper:
        return one.paper == other.paper
    if one.doi and other.doi:
        return one.doi.strip().casefold() == other.doi.strip().casefold()
    return " ".join(one.title.casefold().split()) == " ".join(other.title.casefold().split())


def _same_report(one: FoundPaper, other: FoundPaper) -> bool:
    if one.id == other.id:
        return True
    if one.doi and other.doi:
        return normalise_doi(one.doi) == normalise_doi(other.doi)
    if one.arxiv_id and other.arxiv_id:
        return normalise_arxiv_id(one.arxiv_id) == normalise_arxiv_id(other.arxiv_id)
    if (
        one.pub_type
        and other.pub_type
        and (
            (document_type(one.pub_type) == "preprint")
            != (document_type(other.pub_type) == "preprint")
        )
    ):
        return False
    title = title_key(one.title)
    return (
        bool(title)
        and title == title_key(other.title)
        and [normalise_title(a) for a in one.authors] == [normalise_title(a) for a in other.authors]
        and (not one.year or not other.year or one.year == other.year)
    )


def _paper_basis(paper: FoundPaper) -> dict[str, Any]:
    """Report content and provenance without the time of the current retrieval."""
    return {
        **paper.model_dump(exclude={"source_records"}),
        "source_records": [
            {key: value for key, value in row.items() if key != "retrieved_at"}
            for row in paper.source_records
        ],
    }


def _join_corpus(
    known: dict[str, FoundPaper],
    papers: list[FoundPaper],
    trace: dict,
) -> tuple[list[FoundPaper], dict]:
    aliases = {}
    canonical = {}
    for paper in papers:
        matches = [p for p in known.values() if _same_report(p, paper)]
        prior = matches[0] if len(matches) == 1 else None
        if prior is not None:
            if prior.id != paper.id:
                aliases[paper.id] = prior.id
            paper = paper.model_copy(
                update={
                    "id": prior.id,
                    "doi": paper.doi or prior.doi,
                    "authors": paper.authors or prior.authors,
                    "year": paper.year or prior.year,
                    "abstract": paper.abstract or prior.abstract,
                    "oa_url": paper.oa_url or prior.oa_url,
                    "pub_type": paper.pub_type or prior.pub_type,
                    "retracted": paper.retracted or prior.retracted,
                    "providers": list(dict.fromkeys([*prior.providers, *paper.providers])),
                    "source_records": list(
                        {
                            (r.get("provider"), r.get("source_id")): r
                            for r in [*prior.source_records, *paper.source_records]
                        }.values()
                    ),
                }
            )
        canonical[paper.id] = paper
    provenance = {
        **trace,
        "aliases": aliases,
        "canonical_reports": sorted(
            {aliases.get(p, p) for p in (trace.get("canonical_reports") or canonical)}
        ),
        "retrieved": [
            {**row, "report_id": aliases.get(row.get("report_id"), row.get("report_id"))}
            for row in trace.get("retrieved", [])
        ],
    }
    return list(canonical.values()), provenance


def log_search(
    record: StudyRecord, *, queries: list[str], found: int, records: list[FoundPaper],
    errors: list[str], by: str, sources: list[str] | None = None, proposal: str | None = None,
    trace: dict[str, Any] | None = None,
) -> SearchRun:  # fmt: skip
    """A search on the record, with every paper it found (``records``, duplicates removed)."""
    known = _found_reports(record) if trace else {}
    if trace:
        records, trace = _join_corpus(known, records, trace)
    search = SearchRun(
            queries=queries,
            found=found,
            papers=[r.id for r in records],
            records=list(records),
            errors=errors,
            by=by,
            sources=list(sources or []),
            based_on=[proposal] if proposal else [],
            trace=trace or {},
        )  # fmt: skip
    payloads = [_paper_basis(paper) for paper in records]
    if trace and all(
        paper.id in known and _paper_basis(known[paper.id]) == payload
        for paper, payload in zip(records, payloads, strict=True)
    ):
        comparable = {"protocol_id", "purpose", "target", "filters", "per_query"}
        for earlier in record.items(SearchRun):
            if (
                earlier.queries == search.queries
                and earlier.papers == search.papers
                and [_paper_basis(paper) for paper in earlier.records] == payloads
                and earlier.errors == search.errors
                and earlier.found == search.found
                and earlier.sources == search.sources
                and earlier.based_on == search.based_on
                and all(earlier.trace.get(k) == search.trace.get(k) for k in comparable)
            ):
                return earlier
    return record.append(search)


def source_proposals(record: StudyRecord) -> list[dict[str, Any]]:
    """Show search provenance for sources awaiting selection, outside the evidence counts."""
    admitted: dict[str, list[str]] = {}
    for run in record.items(SearchRun):
        for proposal in run.based_on:
            admitted.setdefault(proposal, []).append(run.id)
    return [
        {
            **proposal.model_dump(mode="json", exclude={"records"}),
            "admitted_searches": admitted.get(proposal.id, []),
        }
        for proposal in record.items(ProposedSources)
    ]


def _found_reports(record: StudyRecord) -> dict[str, FoundPaper]:
    out: dict[str, FoundPaper] = {}
    for run in record.items(SearchRun):
        for paper in run.records:  # type: ignore[attr-defined]
            old = out.get(paper.id)
            out[paper.id] = (
                paper.model_copy(update={"retracted": True})
                if old and old.retracted and not paper.retracted
                else paper
            )
    return out


def found(record: StudyRecord) -> dict[str, FoundPaper]:
    """Every paper, with current metadata and any known retraction."""
    return _found_reports(record)


def full_texts(record: StudyRecord) -> dict[str, FullText]:
    """The full text read of each found paper, by its id (the latest reading)."""
    return {t.paper: t for t in record.items(FullText)}  # type: ignore[attr-defined,misc]


def source_text(record: StudyRecord, paper: FoundPaper) -> str:
    """What a quote of ``paper`` is checked against: its abstract, and its full text when one was
    read."""
    read = full_texts(record).get(paper.id)
    return paper.abstract if read is None else f"{paper.abstract}\n\n{read.text}"


def statuses(record: StudyRecord) -> dict[str, str]:
    """The status of every found paper: ``included`` or ``excluded`` by its latest card (made from
    it, or, for an older card, of the same study), else ``not_screened``."""
    cards = current_cards(record)
    by_paper = {c.paper: c for c in cards if c.paper}
    out: dict[str, str] = {}
    excluded = screening_exclusions(record)
    for paper_id, paper in found(record).items():
        made = by_paper.get(paper_id) or next(
            (c for c in cards if not c.paper and _same_study(c, paper)), None
        )
        out[paper_id] = (
            EXCLUDED
            if paper_id in excluded
            else NOT_SCREENED
            if made is None
            else INCLUDED
            if made.included
            else EXCLUDED
        )
    return out


def rounds_of(record: StudyRecord, paper_id: str) -> list[str]:
    """The screening rounds of the current protocol a paper passed."""
    rules = protocol(record)
    if rules is None or not rules.staged:
        return []
    from logos_question.literature import screening

    return [
        round_name
        for (paper, round_name), d in screening.decisions(record, rules.id).items()
        if paper == paper_id and d.outcome == "pass"
    ]


def unscreened(record: StudyRecord) -> list[str]:
    """The found papers no one screened yet: no card and no decision of any screening round of
    the current protocol (a paper passed at title and waiting for its abstract was screened)."""
    rules = protocol(record)
    decided: set[str] = set()
    if rules is not None and rules.staged:
        from logos_question.literature import screening

        decided = {paper for paper, _ in screening.decisions(record, rules.id)}
    return [
        paper
        for paper, state in statuses(record).items()
        if state == NOT_SCREENED and paper not in decided
    ]


def screening_exclusions(record: StudyRecord) -> dict[str, ScreeningDecision]:
    rules = protocol(record)
    if rules is None or not rules.staged:
        return {}
    from logos_question.literature import screening

    return {
        paper_id: d
        for (paper_id, _), d in screening.decisions(record, rules.id).items()
        if d.outcome == "exclude"
    }


def appraisals(record: StudyRecord) -> dict[str, Appraisal]:
    """The latest appraisal of each card."""
    out: dict[str, Appraisal] = {}
    for a in record.items(Appraisal):
        out[a.card] = a  # type: ignore[attr-defined,assignment]
    return out


def appraise(record: StudyRecord, *, card: str, by: str, **fields: Any) -> Appraisal:
    """An appraisal of a kept card; a person's own appraisal stands as confirmed by them."""
    kept = {c.id for c in current_cards(record) if c.included}
    if card not in kept:
        raise ValueError(f"no kept study {card}: only kept studies are appraised")
    person = not by.startswith("agent:")
    made = Appraisal(
        card=card, proposed_by=by, confirmed_by=by if person else None, based_on=[card], **fields
    )
    return record.append(made)  # type: ignore[return-value]


def confirm(record: StudyRecord, card: str, by: str) -> Appraisal:
    """A person confirms the appraisal an agent proposed for ``card``: a new version."""
    old = appraisals(record).get(card)
    if old is None:
        raise ValueError(f"no appraisal of {card} to confirm")
    fields = old.model_dump(exclude={"id", "based_on", "version", "confirmed_by"})
    made = Appraisal(**fields, confirmed_by=by, version=old.version + 1, based_on=[old.id])
    return record.append(made)  # type: ignore[return-value]


def unappraised(record: StudyRecord) -> list[str]:
    """The kept studies whose appraisal no person confirmed yet."""
    done = {c for c, a in appraisals(record).items() if a.confirmed_by}
    return [c.id for c in current_cards(record) if c.included and c.id not in done]


def prisma(record: StudyRecord) -> dict[str, Any]:
    """The flow of the review, counted from the record: records identified by every search, the
    duplicates removed, the studies screened and the found papers not screened, those set aside by
    reason and by whom (a person or the agent), those kept and those citable (quote checked)."""
    runs: list[SearchRun] = list(record.items(SearchRun))  # type: ignore[arg-type]
    retrieved_reports = {p for r in runs for p in (r.trace.get("canonical_reports") or r.papers)}
    unique = {p for r in runs for p in r.papers}
    identified = sum(r.found for r in runs)
    status = statuses(record)
    cards = current_cards(record)
    aside = [c for c in cards if not c.included]
    kept = [c for c in cards if c.included]
    on_card = {card.paper for card in aside}
    round_exclusions = [
        d for paper, d in screening_exclusions(record).items() if paper not in on_card
    ]
    reasons = [c.criterion or c.reason for c in aside] + [d.criterion for d in round_exclusions]
    actors = [c.proposed_by for c in aside] + [d.by for d in round_exclusions]
    return {
        "searches": len(runs),
        "identified": identified,
        "duplicates": max(identified - len(retrieved_reports), 0),
        **({"not_admitted": len(retrieved_reports - unique)} if retrieved_reports - unique else {}),
        "screened": len(cards) + len(round_exclusions),
        "not_screened": sum(s == NOT_SCREENED for s in status.values()),
        "excluded": len(aside) + len(round_exclusions),
        "excluded_by_reason": dict(Counter(reasons)),
        "excluded_by": dict(
            Counter("agent" if by.startswith("agent:") else "person" for by in actors)
        ),
        "included": len(kept),
        "citable": sum(c.quote_checked for c in kept),
        "failed_sources": sorted({e for r in runs for e in r.errors}),
        "sources": sorted({s for r in runs for s in r.sources}),
    }
