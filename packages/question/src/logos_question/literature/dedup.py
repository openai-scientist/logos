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
    normalise_title,
    title_key,
)


def _stamped(paper: Paper) -> Paper:
    """A provider's own record carries what it said, so a merge can show each source's version."""
    if len(paper.source_records) != 1 or paper.source_records[0].citations is not None:
        return paper
    record = dataclasses.replace(
        paper.source_records[0],
        citations=paper.citation_count,
        has_doi=bool(paper.doi),
        publication_type=paper.pub_type,
    )
    return dataclasses.replace(paper, source_records=(record,))


def _merge(primary: Paper, other: Paper, *, matched_by: str) -> Paper:
    """Merge two records of the same work: keep the richer one, fill gaps, union provenance."""
    other = dataclasses.replace(
        other,
        source_records=tuple(
            dataclasses.replace(r, matched_by=r.matched_by or matched_by)
            for r in other.source_records
        ),
    )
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


def _matches_metadata(one: Paper, other: Paper) -> bool:
    if one.doi and other.doi and normalise_doi(one.doi) != normalise_doi(other.doi):
        return False
    if (
        one.arxiv_id
        and other.arxiv_id
        and (normalise_arxiv_id(one.arxiv_id) != normalise_arxiv_id(other.arxiv_id))
    ):
        return False
    if (
        one.pub_type
        and other.pub_type
        and ((one.pub_type.casefold() == "preprint") != (other.pub_type.casefold() == "preprint"))
    ):
        return False
    return (not one.year or not other.year or one.year == other.year) and (
        [normalise_title(a.name) for a in one.authors]
        == [normalise_title(a.name) for a in other.authors]
    )


def deduplicate(papers: Iterable[Paper]) -> list[Paper]:
    """Match reports by DOI, arXiv id or compatible title, authors and year.

    Papers get stable ids and unique citation keys.
    """
    result: list[Paper] = []
    by_doi: dict[str, int] = {}
    by_arxiv: dict[str, int] = {}
    by_title: dict[str, list[int]] = {}

    def keys(paper: Paper) -> tuple[str, str, str]:
        return (
            normalise_doi(paper.doi),
            normalise_arxiv_id(paper.arxiv_id),
            title_key(paper.title),
        )

    for paper in map(_stamped, papers):
        doi, arxiv, title = keys(paper)
        index = by_doi.get(doi)
        reason = "doi"
        if index is None and arxiv:
            index, reason = by_arxiv.get(arxiv), "arxiv"
        if index is None and title:
            index = next(
                (i for i in by_title.get(title, []) if _matches_metadata(result[i], paper)), None
            )
            reason = "title_author_year"
        if index is None:
            index = len(result)
            result.append(paper)
        else:
            result[index] = _merge(result[index], paper, matched_by=reason)
        merged_doi, merged_arxiv, merged_title = keys(result[index])
        for table, key in (
            (by_doi, merged_doi),
            (by_arxiv, merged_arxiv),
        ):
            if key:
                table[key] = index
        for key in {title, merged_title} - {""}:
            members = by_title.setdefault(key, [])
            if index not in members:
                members.append(index)

    return identify(result)


def identify(papers: Iterable[Paper]) -> list[Paper]:
    """Give every paper its stable id and a distinct citation key: every paper a search, a chase
    or a lookup returns goes through here."""
    identified = [
        dataclasses.replace(
            p,
            paper_id=make_paper_id(
                p.doi,
                p.arxiv_id,
                p.title,
                metadata="|".join(
                    filter(
                        None,
                        [
                            str(p.year or ""),
                            *(normalise_title(a.name) for a in p.authors),
                            "preprint" if p.pub_type.casefold() == "preprint" else "",
                        ],
                    )
                ),
            ),
        )
        for p in papers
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
