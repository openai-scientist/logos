"""The cards of the review: a study kept or set aside, with the passage it rests on.

A card is made from a paper a search found and the record keeps (``FoundPaper``), never from a
title an agent recalls, so a study that does not exist has no card. The quote is checked by code
against the text the source gave (the abstract, or a full text the researcher added), word for
word after Unicode NFC, case folding and collapsing whitespace; an unchecked quote stays on the
card but the card is never cited. A retracted study is set aside whatever the screening said.
"""

from __future__ import annotations

from logos_data.reads import quoted
from logos_data.record import StudyRecord
from logos_question.literature.models import Paper
from logos_question.objects import FoundPaper, Gap, SourceCard

RETRACTED = "the source says the study is retracted"


def found_paper(paper: Paper) -> FoundPaper:
    """What the record keeps of a paper a source returned."""
    return FoundPaper(
        id=paper.paper_id, title=paper.title, doi=paper.doi, year=paper.year,
        abstract=paper.abstract, pub_type=paper.pub_type, retracted=paper.is_retracted,
        providers=list(paper.providers), oa_url=paper.oa_url,
    )  # fmt: skip


def card(
    paper: FoundPaper,
    *,
    included: bool,
    reason: str,
    by: str,
    quote: str = "",
    text: str | None = None,
    criterion: str = "",
    stance: str = "",
) -> SourceCard:
    """The card of ``paper``: ``text`` is the full text the researcher added, else the abstract.
    Its kind of work is the one its source gives (``pub_type``), never guessed."""
    if paper.retracted:
        included, reason = False, RETRACTED
    return SourceCard(
        title=paper.title,
        doi=paper.doi or None,
        quote=quote,
        quote_checked=quoted(quote, text if text is not None else paper.abstract),
        included=included,
        reason=reason,
        criterion=criterion,
        doc_type=paper.pub_type,
        stance=stance,  # type: ignore[arg-type]
        proposed_by=by,
        paper=paper.id,
    )


def current(record: StudyRecord) -> list[SourceCard]:
    """The latest version of each card: those no newer one is based on."""
    items: list[SourceCard] = list(record.items(SourceCard))  # type: ignore[arg-type]
    replaced = {b for c in items for b in c.based_on}
    return [c for c in items if c.id not in replaced]


def citable(record: StudyRecord) -> list[SourceCard]:
    """The cards a question, a gap or a hypothesis may cite: kept, with a checked quote."""
    return [
        c
        for c in current(record)
        if c.included and c.quote_checked  # type: ignore[attr-defined]
    ]


def uncited(record: StudyRecord, refs: list[str]) -> list[str]:
    """The refs of ``refs`` that are not citable cards: what a claim may not rest on."""
    ok = {c.id for c in citable(record)}
    return [r for r in refs if r not in ok]


def gap_problems(gap: Gap, record: StudyRecord) -> list[str]:
    """A gap rests on the cards it cites (``based_on``), every one citable. A gap of kind ``new``
    (nothing answers it) rests on the studies screened in its search, kept or not."""
    if gap.kind == "new":
        screened = {c.id for c in record.items(SourceCard)}
        if not gap.based_on or set(gap.based_on) - screened:
            return ["a new gap cites the screened studies of the search that found nothing"]
        return []
    if not gap.based_on:
        return [f"a {gap.kind} gap cites the studies it rests on"]
    if bad := uncited(record, gap.based_on):
        return [f"the gap cites what is not a kept card with a checked quote: {bad}"]
    return []


def read_by_person(
    *, title: str, text: str, quote: str, included: bool, reason: str, by: str,
    doi: str | None = None, criterion: str = "", doc_type: str = "", stance: str = "",
) -> SourceCard:  # fmt: skip
    """The card of a study a person read themselves and gives the text of: the quote is checked
    against that text, which is not kept. Only a person's route makes a card this way; an
    agent's cards come from a ``Paper`` the search found."""
    return SourceCard(
        title=title, doi=doi or None, quote=quote, quote_checked=quoted(quote, text),
        included=included, reason=reason, criterion=criterion, doc_type=doc_type,
        stance=stance, proposed_by=by,  # type: ignore[arg-type]
    )  # fmt: skip


def recheck(record: StudyRecord, card_id: str, text: str, quote: str | None = None) -> SourceCard:
    """A new version of a card whose quote (or a new ``quote``) is checked against the full
    ``text`` the researcher read; the text itself is not kept."""
    found = [c for c in record.items(SourceCard) if c.id == card_id]  # type: ignore[attr-defined]
    if not found:
        raise ValueError(f"no source card {card_id}")
    old: SourceCard = found[-1]  # type: ignore[assignment]
    if old.reason == RETRACTED:
        raise ValueError("a retracted study is set aside")
    quote = old.quote if quote is None else quote
    fields = old.model_dump(exclude={"id", "based_on", "version"})
    new = SourceCard(
        **{**fields, "quote": quote, "quote_checked": quoted(quote, text)},
        version=old.version + 1,
        based_on=[old.id],
    )
    return record.append(new)  # type: ignore[return-value]
