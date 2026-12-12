"""Literature retrieval and deduplication."""

from logos_question.literature.dedup import deduplicate
from logos_question.literature.models import (
    Author,
    LiteraturePort,
    Paper,
    SearchReport,
    SourceRecord,
    SourceStats,
)
from logos_question.literature.search import FileCache, MultiSourceSearch, build_literature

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
