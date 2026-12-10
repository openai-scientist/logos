"""The literature review of the stage (phase 2), on the record and counted by code.

- **Protocol first**: the criteria are written before any study is screened, so the screening
  follows them instead of the other way round; changing them later keeps the old version and
  needs a reason.
- **Screening**: every card names the protocol line it applied.
- **Search log and PRISMA flow**: every search is recorded; the flow (identified, duplicates,
  screened, set aside by reason and by whom, kept, citable) is counted from the record, never
  written by a model.
- **Appraisal**: each kept study has its design, its risk of bias (RoB 2, ROBINS-I words) and
  whether it applies to this data. An agent proposes; a person confirms. A study from another
  setting serves to frame the question and choose rivals, not to lend its numbers.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_data.record import StudyRecord
from logos_question.cards import RETRACTED
from logos_question.cards import current as current_cards
from logos_question.literature.models import SearchReport
from logos_question.objects import (
    Appraisal,
    Decision,
    LibraryExclusion,
    Protocol,
    SearchRun,
    SourceCard,
)

LIBRARY_PROTOCOL = "library_protocol"


def library_files(record: StudyRecord) -> list[str]:
    """Project PDFs supplied by the storage adapter; standalone records have no library."""
    return list(getattr(record, "library_files", ()))


def library_missing(record: StudyRecord) -> list[str]:
    screened = {c.file for c in current_cards(record) if c.file}
    excluded = {x.file for x in record.items(LibraryExclusion)}
    return sorted(set(library_files(record)) - screened - excluded)


def library_card_ids(record: StudyRecord) -> list[str]:
    return sorted(c.id for c in current_cards(record) if c.file in library_files(record))


def library_screened(record: StudyRecord) -> bool:
    return not library_missing(record)


def exclude_unreadable(record: StudyRecord, *, file: str, reason: str, by: str) -> LibraryExclusion:
    if file not in library_files(record):
        raise ValueError("the PDF is not in this project's library")
    if file not in library_missing(record):
        raise ValueError("the PDF was already screened or excluded")
    if not reason.strip():
        raise ValueError("an unreadable PDF needs an exclusion reason")
    return record.append(LibraryExclusion(file=file, reason=reason.strip(), by=by))  # type: ignore[return-value]


def library_protocol_ready(record: StudyRecord) -> bool:
    """Only an explicitly approved, current, library-grounded protocol permits outside search."""
    if not library_files(record):
        return True
    if not library_protocol_grounded(record):
        return False
    latest = protocol(record)
    assert latest is not None
    responses = [
        d for d in record.items(Decision)
        if d.stop == LIBRARY_PROTOCOL and d.subject == latest.id
        and not d.by.startswith("agent:")
    ]
    latest_response = responses[-1] if responses else None
    return (
        latest_response is not None
        and latest_response.choice == "approve"
        and latest_response.known
        and latest_response.response in ("choose", "answer")
    )


def library_protocol_grounded(record: StudyRecord) -> bool:
    if not library_files(record) or not library_screened(record):
        return False
    latest = protocol(record)
    if (latest is None or latest.version < 2
            or set(latest.library_snapshot) != set(library_files(record))
            or latest.library_cards_snapshot != library_card_ids(record)):  # fmt: skip
        return False
    kept = {c.id for c in current_cards(record) if c.file and c.included}
    lines = [*latest.include, *latest.exclude, *latest.queries]
    if kept:
        if not lines or any(not latest.library_sources.get(line) for line in lines):
            return False
        if any(
            any(not ref.startswith("card:") or ref[5:] not in kept
                for ref in latest.library_sources[line]) for line in lines
        ):
            return False
    elif not latest.library_fallback.strip():
        return False
    return True


def check_protocol_approval(record: StudyRecord, subject: str, choice: str) -> None:
    latest = protocol(record)
    if latest is None or latest.id != subject or choice != "approve":
        raise ValueError("approve the current protocol by its ID")
    if not library_protocol_grounded(record):
        raise ValueError("screen the library and ground every protocol line before approval")


def require_library_ready(record: StudyRecord) -> None:
    if missing := library_missing(record):
        raise ValueError(f"screen every project PDF before outside search: {missing}")
    if not library_protocol_ready(record):
        raise ValueError(
            "ask the researcher to approve the library-guided protocol before outside search"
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
    library_sources: dict[str, list[str]] | None = None,
    library_fallback: str = "",
) -> Protocol:
    """The protocol, or a new version of it; once a study was screened, a change needs a reason."""
    old = protocol(record)
    screened = any(True for _ in record.items(SourceCard))
    if old is not None and screened and not reason.strip():
        raise ValueError("studies were screened on the protocol: a change needs a reason")
    made = Protocol(
        include=list(include),
        exclude=list(exclude or []),
        queries=list(queries or []),
        by=by,
        reason=reason.strip(),
        version=1 if old is None else old.version + 1,
        based_on=[] if old is None else [old.id],
        library_sources={k: list(v) for k, v in (library_sources or {}).items()},
        library_fallback=library_fallback.strip(),
        library_snapshot=library_files(record),
        library_cards_snapshot=library_card_ids(record),
    )
    if made.library_sources:
        kept = {c.id for c in current_cards(record) if c.file and c.included}
        lines = set([*made.include, *made.exclude, *made.queries])
        if set(made.library_sources) != lines or any(
            not refs or any(not ref.startswith("card:") or ref[5:] not in kept for ref in refs)
            for refs in made.library_sources.values()
        ):
            raise ValueError("each protocol line names kept library cards as card:<id> sources")
    return record.append(made)  # type: ignore[return-value]


def screen(record: StudyRecord, card: SourceCard) -> SourceCard:
    """Put a screened card on the record: refused before a protocol, or when its ``criterion`` is
    not a line of the protocol."""
    rules = protocol(record)
    if card.file and hasattr(record, "library_files") and card.file not in library_files(record):
        raise ValueError("the PDF is not in this project's library")
    if card.file and any(x.file == card.file for x in record.items(LibraryExclusion)):
        raise ValueError("the PDF was excluded as unreadable")
    if rules is None:
        raise ValueError("write the protocol's criteria before screening any study")
    lines = [*rules.include, *rules.exclude]
    if card.reason != RETRACTED and card.criterion not in lines:
        raise ValueError(f"name the protocol line the screening applied, one of {lines}")
    if card.file:
        older = [c for c in current_cards(record) if c.file == card.file]
        if older:
            fields = card.model_dump(exclude={"id", "version", "based_on"})
            card = SourceCard(
                **fields, version=max(c.version for c in older) + 1,
                based_on=[c.id for c in older],
            )
    return record.append(card)  # type: ignore[return-value]


def log_search(
    record: StudyRecord, *, queries: list[str], found: int, papers: list[str], errors: list[str],
    by: str, origin: str = "search", seed_cards: list[str] | None = None,
    paper_seeds: dict[str, list[str]] | None = None,
) -> SearchRun:  # fmt: skip
    return record.append(  # type: ignore[return-value]
        SearchRun(queries=queries, found=found, papers=papers, errors=errors, by=by,
                  origin=origin, seed_cards=list(seed_cards or []),
                  paper_seeds={k: list(v) for k, v in (paper_seeds or {}).items()})
    )


def paper_library_sources(record: StudyRecord, paper_id: str) -> list[str]:
    """Library card ancestry from the logged citation chase that returned this paper."""
    runs = [r for r in record.items(SearchRun) if paper_id in r.papers]
    if not runs or runs[-1].origin != "related":
        return []
    held = {c.id: c for c in current_cards(record) if c.included}
    out: list[str] = []
    for seed in runs[-1].paper_seeds.get(paper_id, []):
        card = held.get(seed)
        if card is None:
            continue
        out.extend([card.id] if card.file else card.related_to_library)
    return list(dict.fromkeys(out))


def chase_paper_seeds(
    report: SearchReport, seeds: list[str], directions: list[str]
) -> dict[str, list[str]]:
    """Only attach a seed when a provider record from that query survived deduplication."""
    evidence: dict[tuple[str, str], set[str]] = {}
    requested = set(seeds)
    for query, providers in report.ranked.items():
        direction, sep, seed = query.partition(":")
        if not sep or direction not in directions or seed not in requested:
            continue
        for ranked in providers.values():
            for paper in ranked:
                for source in paper.source_records:
                    if source.provider and source.source_id:
                        evidence.setdefault((source.provider, source.source_id), set()).add(seed)
    out: dict[str, list[str]] = {}
    for paper in report.papers:
        found = set().union(*(
            evidence.get((source.provider, source.source_id), set())
            for source in paper.source_records
        ))
        if found:
            out[paper.paper_id] = sorted(found)
    return out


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
    duplicates removed, the studies screened, those set aside by reason and by whom (a person or
    the agent), those kept and those citable (quote checked)."""
    runs: list[SearchRun] = list(record.items(SearchRun))  # type: ignore[arg-type]
    unique = {p for r in runs for p in r.papers}
    found = sum(r.found for r in runs)
    cards = current_cards(record)
    aside = [c for c in cards if not c.included]
    kept = [c for c in cards if c.included]
    return {
        "searches": len(runs),
        "identified": found,
        "duplicates": max(found - len(unique), 0),
        "screened": len(cards),
        "from_library": sum(1 for c in cards if c.file),
        "excluded": len(aside),
        "excluded_by_reason": dict(Counter(c.criterion or c.reason for c in aside)),
        "excluded_by": dict(
            Counter("agent" if c.proposed_by.startswith("agent:") else "person" for c in aside)
        ),
        "included": len(kept),
        "citable": sum(c.quote_checked for c in kept),
        "failed_sources": sorted({e for r in runs for e in r.errors}),
    }
