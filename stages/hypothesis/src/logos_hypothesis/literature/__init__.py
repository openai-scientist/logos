"""Literature retrieval, deduplication, BibTeX export and novelty assessment."""

from logos_hypothesis.literature.citations import papers_to_bibtex
from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import (
    Author,
    LiteraturePort,
    Paper,
    SearchReport,
    SourceRecord,
    SourceStats,
)
from logos_hypothesis.literature.search import FileCache, MultiSourceSearch, build_literature

__all__ = [
    "Author",
    "FileCache",
    "LiteraturePort",
    "MultiSourceSearch",
    "Paper",
    "SearchReport",
    "SourceRecord",
    "SourceStats",
    "build_literature",
    "deduplicate",
    "papers_to_bibtex",
]
