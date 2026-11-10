"""Deduplication and identity of papers."""

from __future__ import annotations

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import (
    Author,
    Paper,
    SourceRecord,
    make_paper_id,
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
)


def mk(title: str, provider: str, sid: str, **kw: object) -> Paper:
    return Paper(
        paper_id="",
        title=title,
        source_records=(
            SourceRecord(provider, sid, f"https://{provider}/{sid}", "2026-01-01T00:00:00Z"),
        ),
        **kw,  # type: ignore[arg-type]
    )


def test_each_merged_record_keeps_what_its_source_said() -> None:
    papers = [
        mk("Sparse attention", "arxiv", "2301.1", arxiv_id="2301.1", citation_count=0),
        mk("Sparse attention", "openalex", "W9", doi="10.1/s", citation_count=40),
        mk("Sparse attention", "openalex", "W9", doi="10.1/s", citation_count=40),  # same record
    ]
    (paper,) = deduplicate(papers)
    kept, other = paper.source_records  # the record whose metadata was kept comes first
    assert (kept.provider, kept.citations, kept.has_doi) == ("openalex", 40, True)
    assert (other.provider, other.citations, other.has_doi) == ("arxiv", 0, False)
    again = Paper.from_dict(paper.to_dict())
    assert again.source_records == paper.source_records


def test_normalisers() -> None:
    assert normalise_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert normalise_doi("doi:10.1/x ") == "10.1/x"
    assert normalise_arxiv_id("arXiv:2301.00001v3") == "2301.00001"
    assert normalise_arxiv_id("https://arxiv.org/abs/2301.00001v2") == "2301.00001"
    assert normalise_title("A  Study: of ÉCOLE!") == "a study of ecole"


def test_dedup_by_doi_arxiv_and_title_merges_provenance() -> None:
    papers = [
        mk("Sleep and exams", "openalex", "W1", doi="10.1/A", citation_count=10),
        mk(
            "Sleep & Exams!",
            "semantic_scholar",
            "S1",
            doi="https://doi.org/10.1/a",
            abstract="Long abstract",
        ),
        mk("Other title entirely", "arxiv", "2301.00001", arxiv_id="2301.00001v1"),
        mk("Different words", "openalex", "W2", arxiv_id="arXiv:2301.00001"),
        mk("Same Title", "openalex", "W3"),
        mk("same title", "arxiv", "x"),
        mk("Unique one", "arxiv", "u"),
    ]
    unique = deduplicate(papers)

    assert len(unique) == 4
    first = next(p for p in unique if p.doi)
    assert first.abstract == "Long abstract"  # gap filled from the other record
    assert {r.provider for r in first.source_records} == {"openalex", "semantic_scholar"}
    assert all(p.source_records for p in unique)


def test_ids_are_stable_and_derived_from_identity() -> None:
    assert make_paper_id("10.1/A", "", "t") == make_paper_id("https://doi.org/10.1/a", "x", "other")
    assert make_paper_id("", "2301.00001v2", "t") == make_paper_id("", "2301.00001", "u")
    assert make_paper_id("", "", "A Title") == make_paper_id("", "", "a  title!")
    assert make_paper_id("10.1/a", "", "t").startswith("p-")
    one = deduplicate([mk("Same", "a", "1", doi="10.1/z")])
    two = deduplicate([mk("Same", "b", "2", doi="10.1/z"), mk("Zed", "b", "3")])
    assert one[0].paper_id == two[0].paper_id


def test_cite_keys_are_unique() -> None:
    author = (Author("Jane Smith"),)
    papers = [
        mk(
            f"Transformer variant {i} notes",
            "oa",
            str(i),
            authors=author,
            year=2024,
            doi=f"10.1/{i}",
        )
        for i in range(3)
    ]
    unique = deduplicate(papers)
    keys = [p.cite_key for p in unique]
    assert len(set(keys)) == 3 and keys[0] == "smith2024transformer"


def test_paper_roundtrip_through_dict_keeps_provenance_and_key() -> None:
    original = deduplicate([mk("Roundtrip paper", "openalex", "W7", doi="10.1/r", year=2020)])[0]
    restored = Paper.from_dict(original.to_dict())
    assert restored == original and restored.cite_key == original.cite_key
