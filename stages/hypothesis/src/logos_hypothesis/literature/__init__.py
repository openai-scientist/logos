"""Literature retrieval and deduplication."""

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
]
