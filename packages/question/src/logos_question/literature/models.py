"""Literature data models: papers, provenance records and search reports."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def normalise_doi(doi: str) -> str:
    value = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    return value.strip()


def normalise_arxiv_id(arxiv_id: str) -> str:
    value = arxiv_id.strip()
    value = re.sub(r"^(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv:)", "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?:v\d+)?(?:\.pdf)?$", "", value)
    return value


def normalise_title(title: str) -> str:
    normalized = unicodedata.normalize("NFKC", title.casefold()).replace("-", " ")
    # Fold Latin accents without dropping letters or vowel signs from other scripts.
    folded = "".join(
        unicodedata.normalize("NFKD", char).encode("ascii", "ignore").decode() or char
        for char in normalized
        if char.isalnum() or char.isspace() or unicodedata.category(char).startswith("M")
    )
    return " ".join(folded.split())


def title_key(title: str) -> str:
    """The one key that says two titles name the same work: the normalised title without spaces,
    so "non-linear", "non linear" and "nonlinear" match. Dedup and the candidates check share it."""
    return normalise_title(title).replace(" ", "")


def open_first(urls: Iterable[str]) -> list[str]:
    """The open addresses of one work, each once, a PDF's before a page's."""
    kept = dict.fromkeys(u.strip() for u in urls if u and u.strip())
    return sorted(kept, key=lambda u: "pdf" not in u.lower())


def make_paper_id(doi: str, arxiv_id: str, title: str, *, metadata: str = "") -> str:
    """Stable internal id: derived from DOI, else arXiv id, else normalised title."""
    if doi:
        basis = f"doi:{normalise_doi(doi)}"
    elif arxiv_id:
        basis = f"arxiv:{normalise_arxiv_id(arxiv_id)}"
    else:
        basis = f"title:{normalise_title(title)}" + (f":{metadata}" if metadata else "")
    return "p-" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Author:
    name: str
    affiliation: str = ""

@dataclass(frozen=True)
class SourceRecord:
    """Where and when a paper record was retrieved."""

    provider: str
    source_id: str
    url: str = ""
    retrieved_at: str = field(default_factory=utc_now_iso)
    #: What this source's own record said, kept when duplicates merge (None: not recorded).
    citations: int | None = None
    has_doi: bool | None = None
    publication_type: str = ""
    matched_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "source_id": self.source_id,
            "url": self.url,
            "retrieved_at": self.retrieved_at,
        }
        if self.citations is not None:
            out["citations"] = self.citations
        if self.has_doi is not None:
            out["has_doi"] = self.has_doi
        if self.publication_type:
            out["publication_type"] = self.publication_type
        if self.matched_by:
            out["matched_by"] = self.matched_by
        return out


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    authors: tuple[Author, ...] = ()
    year: int = 0
    abstract: str = ""
    venue: str = ""
    citation_count: int = 0
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""
    source_records: tuple[SourceRecord, ...] = ()
    #: True when the source says the work is retracted; False when it says nothing.
    is_retracted: bool = False
    #: What the source's own record says about where the work appeared; empty when it says
    #: nothing. Nothing here is ever guessed.
    volume: str = ""
    issue: str = ""
    pages: str = ""
    #: The source's own publication type, as it words it (``journal-article``, ``preprint``).
    pub_type: str = ""
    #: Every address where a source says an open-access copy of the work can be read, PDFs first.
    oa_urls: tuple[str, ...] = ()

    @property
    def providers(self) -> tuple[str, ...]:
        seen: list[str] = []
        for record in self.source_records:
            if record.provider not in seen:
                seen.append(record.provider)
        return tuple(seen)

@dataclass
class SourceStats:
    """Per-provider outcome of one search report."""

    requests: int = 0
    papers: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "papers": self.papers,
            "errors": list(self.errors),
        }


@dataclass
class SearchReport:
    """Deduplicated result of a multi-query, multi-provider search."""

    papers: list[Paper] = field(default_factory=list)
    per_source: dict[str, SourceStats] = field(default_factory=dict)
    per_query: dict[str, dict[str, int]] = field(default_factory=dict)
    #: The papers each source returned for each query, in the source's own rank order, before
    #: deduplication: query -> source -> papers.
    ranked: dict[str, dict[str, list[Paper]]] = field(default_factory=dict)
    #: How many papers a source holds for a citation query, of which it gave the most cited.
    held: dict[str, int] = field(default_factory=dict)

    @property
    def errors(self) -> list[str]:
        return [f"{name}: {err}" for name, s in self.per_source.items() for err in s.errors]


@runtime_checkable
class LiteraturePort(Protocol):
    async def search(
        self,
        queries: list[str],
        *,
        limit: int,
        year_min: int = 0,
        sources: Mapping[str, Collection[str]] | None = None,
    ) -> SearchReport: ...

    async def lookup(
        self, dois: list[str], *, only: Collection[str] | None = None
    ) -> SearchReport: ...
