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
from logos_question.objects import Appraisal, Protocol, SearchRun, SourceCard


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
    )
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
    # screening a study again replaces its card: the latest screening is the one that counts
    earlier = [c.id for c in current_cards(record) if _same_study(c, card)]
    if earlier:
        fields = card.model_dump(exclude={"id"})
        card = SourceCard(**{**fields, "based_on": sorted({*card.based_on, *earlier})})
    return record.append(card)  # type: ignore[return-value]


def _same_study(one: SourceCard, other: SourceCard) -> bool:
    """Two cards of one study: the same DOI, or the same title when either has no DOI."""
    if one.doi and other.doi:
        return one.doi.strip().casefold() == other.doi.strip().casefold()
    return " ".join(one.title.casefold().split()) == " ".join(other.title.casefold().split())


def log_search(
    record: StudyRecord, *, queries: list[str], found: int, papers: list[str], errors: list[str],
    by: str, sources: list[str] | None = None,
) -> SearchRun:  # fmt: skip
    return record.append(  # type: ignore[return-value]
        SearchRun(
            queries=queries,
            found=found,
            papers=papers,
            errors=errors,
            by=by,
            sources=list(sources or []),
        )  # fmt: skip
    )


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
        "excluded": len(aside),
        "excluded_by_reason": dict(Counter(c.criterion or c.reason for c in aside)),
        "excluded_by": dict(
            Counter("agent" if c.proposed_by.startswith("agent:") else "person" for c in aside)
        ),
        "included": len(kept),
        "citable": sum(c.quote_checked for c in kept),
        "failed_sources": sorted({e for r in runs for e in r.errors}),
        "sources": sorted({s for r in runs for s in r.sources}),
    }
