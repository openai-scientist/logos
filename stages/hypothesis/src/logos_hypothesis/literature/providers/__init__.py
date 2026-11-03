"""Literature providers: OpenAlex, Crossref, Semantic Scholar and arXiv."""

from logos_hypothesis.literature.providers.arxiv import ArxivProvider
from logos_hypothesis.literature.providers.crossref import CrossrefProvider
from logos_hypothesis.literature.providers.http import CircuitBreaker, ProviderError
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider

__all__ = [
    "ArxivProvider",
    "CircuitBreaker",
    "CrossrefProvider",
    "OpenAlexProvider",
    "ProviderError",
    "SemanticScholarProvider",
]
