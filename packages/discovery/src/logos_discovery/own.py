"""Tell whether a candidate is the dataset the run already holds."""

import re

from logos_contract.artifacts.discovery import Candidate

__all__ = ["is_own_dataset"]

_WORDS = re.compile(r"[\W_]+")
_DOI = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+")


def _title(text: str) -> str:
    return _WORDS.sub(" ", text.casefold()).strip()


def _dois(text: str) -> set[str]:
    """The DOIs in ``text``, in any spelling (bare, ``doi:``, a doi.org link), lower case and
    without trailing punctuation."""
    return {match.rstrip(".,;:)]").casefold() for match in _DOI.findall(text)}


def is_own_dataset(candidate: Candidate, *, title: str, citation: str | None) -> bool:
    """The candidate is the run's dataset: its DOI is one of the DOIs the data card's citation
    names, or its title is the card's title (ignoring case and punctuation)."""
    doi = _dois(candidate.doi or "")
    return bool(doi & _dois(citation or "")) or (
        bool(_title(candidate.title)) and _title(candidate.title) == _title(title)
    )
