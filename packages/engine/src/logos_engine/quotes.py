"""Checking that a quote is a source's own words: the one comparison every stage and the PI use."""

import re
import unicodedata

#: A shorter passage ("the", "we found") proves nothing about the source.
MIN_QUOTE_WORDS = 4

_QUOTE_FOLD = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
        "\u2212": "-", "\u00a0": " ",
    }
)  # fmt: skip


def normalise_quote(text: str) -> str:
    """The form a quote and its abstract are compared in.

    Only differences that carry no meaning are removed: Unicode width and ligature forms, curly
    quotes and dash variants, HTML/JATS tags some sources leave in abstracts, letter case, runs of
    white space, and quote marks or ellipses wrapped around the passage. Words, numbers and their
    order must match exactly.
    """
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_FOLD)
    text = re.sub(r"<[^>]{1,40}>", " ", text)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text.strip(" \"'.…").strip()
