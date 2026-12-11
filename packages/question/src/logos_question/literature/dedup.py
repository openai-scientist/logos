"""Deduplication with provenance merging and stable identifiers."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

from logos_question.literature.models import (
    Paper,
    SourceRecord,
    make_paper_id,
    normalise_arxiv_id,
    normalise_doi,
    title_key,
)


def _stamped(paper: Paper) -> Paper:
    """A provider's own record carries what it said, so a merge can show each source's version."""
    if len(paper.source_records) != 1 or paper.source_records[0].citations is not None:
        return paper
    record = dataclasses.replace(
        paper.source_records[0], citations=paper.citation_count, has_doi=bool(paper.doi)
    )
    return dataclasses.replace(paper, source_records=(record,))


def _merge(primary: Paper, other: Paper) -> Paper:
    """Merge two records of the same work: keep the richer one, fill gaps, union provenance."""
    if (other.citation_count, len(other.abstract)) > (
        primary.citation_count,
        len(primary.abstract),
    ):
        primary, other = other, primary
    seen: set[tuple[str, str]] = set()
    records: list[SourceRecord] = []
    for record in (*primary.source_records, *other.source_records):
        key = (record.provider, record.source_id)
        if key not in seen:
            seen.add(key)
            records.append(record)
    return dataclasses.replace(
        primary,
        doi=primary.doi or other.doi,
        arxiv_id=primary.arxiv_id or other.arxiv_id,
        abstract=primary.abstract or other.abstract,
        venue=primary.venue or other.venue,
        url=primary.url or other.url,
        year=primary.year or other.year,
        published=primary.published or other.published,
        authors=primary.authors or other.authors,
        is_retracted=primary.is_retracted or other.is_retracted,
        volume=primary.volume or other.volume,
        issue=primary.issue or other.issue,
        pages=primary.pages or other.pages,
        pub_type=primary.pub_type or other.pub_type,
        oa_url=primary.oa_url or other.oa_url,
        source_records=tuple(records),
    )


def deduplicate(papers: Iterable[Paper]) -> list[Paper]:
    """Collapse duplicates by DOI, then arXiv id, then normalised title.

    Papers get stable ids and unique citation keys.
    """
    result: list[Paper] = []
    by_doi: dict[str, int] = {}
    by_arxiv: dict[str, int] = {}
    by_title: dict[str, int] = {}

    def keys(paper: Paper) -> tuple[str, str, str]:
        return (
            normalise_doi(paper.doi),
            normalise_arxiv_id(paper.arxiv_id),
            title_key(paper.title),
        )

    for paper in map(_stamped, papers):
        doi, arxiv, title = keys(paper)
        index = None
        for table, key in ((by_doi, doi), (by_arxiv, arxiv), (by_title, title)):
            if key and key in table:
                index = table[key]
                break
        if index is None:
            index = len(result)
            result.append(paper)
        else:
            result[index] = _merge(result[index], paper)
        merged_doi, merged_arxiv, merged_title = keys(result[index])
        for table, key in (
            (by_doi, merged_doi),
            (by_arxiv, merged_arxiv),
            (by_title, merged_title),
        ):
            if key:
                table[key] = index

    return identify(result)


def identify(papers: Iterable[Paper]) -> list[Paper]:
    """Give every paper its stable id and a distinct citation key: every paper a search, a chase
    or a lookup returns goes through here."""
    identified = [
        dataclasses.replace(p, paper_id=make_paper_id(p.doi, p.arxiv_id, p.title)) for p in papers
    ]
    return assign_unique_cite_keys(identified)


def assign_unique_cite_keys(papers: list[Paper], taken: Iterable[str] = ()) -> list[Paper]:
    """Give every paper a distinct BibTeX key (``a``, ``b`` ... suffixes on collisions).

    ``taken`` are keys of papers outside this list that the new keys must not repeat."""
    used: dict[str, int] = {}
    keys = set(taken)
    out: list[Paper] = []
    for paper in papers:
        base = paper.derived_cite_key()
        key = base
        while key in keys:
            count = used.get(base, 0) + 1
            used[base] = count
            key = f"{base}{_suffix(count)}"
        keys.add(key)
        out.append(dataclasses.replace(paper, bib_key=key))
    return out


def _suffix(index: int) -> str:
    letters = ""
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(ord("a") + rem) + letters
    return letters
