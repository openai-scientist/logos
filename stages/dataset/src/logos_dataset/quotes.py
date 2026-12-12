"""Whether a quote is in a document: after Unicode NFC, case folding and collapsing whitespace,
the quote must be a part of the document's text, word for word. Nothing looser: a paraphrase is no
quote."""

from logos_data.reads import normal, quoted

__all__ = ["normal", "quoted"]
