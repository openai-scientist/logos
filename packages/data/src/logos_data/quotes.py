"""Whether a quote is in a document: after Unicode NFC, case folding and collapsing whitespace,
the quote must be a part of the document's text, word for word. Nothing looser: a paraphrase is no
quote."""

from __future__ import annotations

import unicodedata


def normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def quoted(quote: str | None, document: str) -> bool:
    found = normal(quote or "")
    return bool(found) and found in normal(document)
