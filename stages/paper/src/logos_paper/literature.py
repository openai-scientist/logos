"""The references a paper may cite: the included records of the Literature Base, each with its
evidence card's quotes and the metadata doi.org returns for its DOI.

A record is citable only when its DOI resolves: doi.org answers with readable metadata (authors,
title, journal, year) whose title names the record's work. The quotes are the card's verified
quotes, by id: ``population``, ``setting``, ``design``, ``sample_size``, ``effect1`` ... A
sentence cites a card with the quote that supports it, ``{{cite:<card>#<quote id>}}``."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from logos_contract.handoff import LiteratureBase

from logos_paper.document import Reference

#: Looks up one DOI: the CSL JSON of the record, or raises.
Resolver = Callable[[str, float], Mapping[str, Any]]

_ENTRY = re.compile(r"@article\{([^,]+),\n(.*?)\n\}", re.S)
_FIELD = re.compile(r"\s*(\w+) = \{(.*)\},?$")
_QUOTED = ("population", "setting", "design", "sample_size")
_CSL = "application/vnd.citationstyles.csl+json"
_WORD = re.compile(r"[a-z0-9]{4,}")
#: The share of the shorter title's words the other title must hold to name the same work.
_SAME_WORK = 0.6


def doi_metadata(doi: str, timeout_seconds: float) -> Mapping[str, Any]:
    """The CSL JSON doi.org gives for ``doi``; ``httpx.HTTPError`` when it does not answer."""
    response = httpx.get(
        f"https://doi.org/{doi}",
        headers={"Accept": _CSL},
        timeout=timeout_seconds,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.json()


def bibtex_fields(bibtex: str) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    for key, body in _ENTRY.findall(bibtex):
        fields = {}
        for line in body.splitlines():
            match = _FIELD.match(line)
            if match:
                fields[match[1]] = match[2]
        entries[key.strip()] = fields
    return entries


def card_quotes(card: Mapping[str, Any]) -> dict[str, str]:
    quotes = {
        name: (card.get(name) or {}).get("quote")
        for name in _QUOTED
        if (card.get(name) or {}).get("quote")
    }
    for index, effect in enumerate(card.get("effects") or [], start=1):
        if effect.get("quote"):
            quotes[f"effect{index}"] = effect["quote"]
    return quotes


def _authors(csl: Mapping[str, Any]) -> list[str]:
    names = []
    for author in csl.get("author") or []:
        if not isinstance(author, Mapping):
            raise ValueError("an author is not a name record")
        family, given = author.get("family"), author.get("given")
        if family:
            initials = " ".join(f"{part[0]}." for part in (given or "").replace("-", " ").split())
            names.append(f"{family}, {initials}".strip().rstrip(","))
        elif author.get("literal"):
            names.append(author["literal"])
    return names


def _year(csl: Mapping[str, Any]) -> int | None:
    for key in ("issued", "published-print", "published-online", "created"):
        parts = (csl.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])  # ValueError when the year is not a number
    return None


def _text(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return " ".join(str(value or "").split())


def same_work(title: str, other: str) -> bool:
    """Whether two titles name one work: most words of the shorter are in the longer; titles of
    short words only must be equal."""
    words, other_words = set(_WORD.findall(title.lower())), set(_WORD.findall(other.lower()))
    if not words or not other_words:
        return " ".join(re.findall(r"\w+", title.lower())) == " ".join(
            re.findall(r"\w+", other.lower())
        )
    shorter = min(words, other_words, key=len)
    return len(words & other_words) / len(shorter) >= _SAME_WORK


def build_references(
    base: LiteratureBase, resolve: Resolver, timeout_seconds: float
) -> tuple[list[Reference], list[str]]:
    """One reference per evidence card of an included record, and one problem per record whose
    DOI is missing, does not resolve, answers unreadable metadata or names another work (those
    references stay, unresolved, and are not citable)."""
    bib = bibtex_fields(base.bibtex)
    problems: list[str] = []
    references: list[Reference] = []
    for card in base.evidence_cards:
        record_id = card["record_id"]
        fields = bib.get(record_id)
        if fields is None:
            continue  # a card of a record the screening excluded is not a reference
        doi = fields.get("doi", "").strip()
        reference = Reference(
            card_id=card["card_id"],
            record_id=record_id,
            key=record_id,
            title=fields.get("title", ""),
            year=int(fields["year"]) if fields.get("year", "").isdigit() else None,
            doi=doi,
            quotes=card_quotes(card),
        )
        if not doi:
            problems.append(f"{record_id} has no DOI")
            references.append(reference)
            continue
        try:
            csl = resolve(doi, timeout_seconds)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            problems.append(f"{record_id}: doi.org did not resolve {doi} ({type(exc).__name__})")
            references.append(reference)
            continue
        try:
            update = {
                "authors": _authors(csl),
                "title": _text(csl.get("title")) or reference.title,
                "journal": _text(csl.get("container-title")),
                "year": _year(csl) or reference.year,
                "resolved": True,
            }
        except (AttributeError, TypeError, ValueError, IndexError) as exc:
            problems.append(f"{record_id}: doi.org answered unreadable metadata for {doi} ({exc})")
            references.append(reference)
            continue
        if not reference.title:
            problems.append(f"{record_id}: the record has no title to compare with doi.org's")
            references.append(reference)
            continue
        if not same_work(reference.title, update["title"]):
            problems.append(
                f"{record_id}: doi.org names another work for {doi} "
                f"('{update['title'][:80]}', the record says '{reference.title[:80]}')"
            )
            references.append(reference)
            continue
        references.append(reference.model_copy(update=update))
    return references, problems
