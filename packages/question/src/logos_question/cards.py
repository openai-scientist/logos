"""The cards of the review: a study kept or set aside, with the passage it rests on.

A card is made from a ``Paper`` the search found, never from a title an agent recalls, so a study
that does not exist has no card. The quote is checked by code against the text the source gave
(the abstract, or a full text the researcher added), word for word after Unicode NFC, case
folding and collapsing whitespace; an unchecked quote stays on the card but the card is never
cited. A retracted study is set aside whatever the screening said.
"""

from __future__ import annotations

from logos_data.quotes import quoted
from logos_data.record import StudyRecord
from logos_question.literature.models import Paper
from logos_question.objects import Gap, SourceCard

RETRACTED = "the source says the study is retracted"


def card(
    paper: Paper,
    *,
    included: bool,
    reason: str,
    by: str,
    quote: str = "",
    text: str | None = None,
) -> SourceCard:
    """The card of ``paper``: ``text`` is the full text the researcher added, else the abstract."""
    if paper.is_retracted:
        included, reason = False, RETRACTED
    return SourceCard(
        title=paper.title,
        doi=paper.doi or None,
        quote=quote,
        quote_checked=quoted(quote, text if text is not None else paper.abstract),
        included=included,
        reason=reason,
        proposed_by=by,
    )


def citable(record: StudyRecord) -> list[SourceCard]:
    """The cards a question, a gap or a hypothesis may cite: kept, with a checked quote."""
    return [
        c
        for c in record.items(SourceCard)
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
