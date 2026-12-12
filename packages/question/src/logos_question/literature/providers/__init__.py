"""Literature providers: OpenAlex, Crossref, Semantic Scholar and arXiv."""

from logos_question.literature.providers.arxiv import ArxivProvider
from logos_question.literature.providers.crossref import CrossrefProvider
from logos_question.literature.providers.http import CircuitBreaker, ProviderError
from logos_question.literature.providers.openalex import OpenAlexProvider
from logos_question.literature.providers.semantic_scholar import SemanticScholarProvider

__all__ = [
    "ArxivProvider",
    "CircuitBreaker",
    "CrossrefProvider",
    "OpenAlexProvider",
    "ProviderError",
    "SemanticScholarProvider",
]
