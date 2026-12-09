"""The project's own library: PDFs the researcher uploaded, read as sources of the review.

A study of the library becomes a card like any other: the quote is checked by code against the
text extracted from the stored file (by the Data stage's ``extract_text``), never against words
an agent gives, so a passage the PDF does not hold leaves the card uncitable.
The card keeps the file it was read from (``file``), so the review's flow counts what came from
the researcher's library apart from what a search found.
"""

from __future__ import annotations

import re

from logos_dataset.quotes import quoted
from logos_question.objects import SourceCard

#: A DOI as printed on a paper: 10.<registrant>/<suffix>, up to a space or a closing mark.
DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]*[^\s\"<>.,;)\]])", re.IGNORECASE)


def doi_in(text: str) -> str | None:
    """The first DOI printed in ``text``, lower case, or None."""
    found = DOI.search(text or "")
    return found.group(1).lower() if found else None


def card_from_file(
    *, file_id: str, text: str, title: str, quote: str, included: bool, reason: str, by: str,
    doi: str | None = None, criterion: str = "",
) -> SourceCard:  # fmt: skip
    """The card of a study read from the library file ``file_id`` whose extracted ``text`` is
    given by the server: the quote is checked against that text, which is not kept."""
    if not text.strip():
        raise ValueError("the file holds no text to check a quote against (a scanned PDF?)")
    return SourceCard(
        title=title, doi=(doi or doi_in(text) or None), quote=quote,
        quote_checked=quoted(quote, text), included=included, reason=reason,
        criterion=criterion, proposed_by=by, file=file_id,
    )  # fmt: skip
