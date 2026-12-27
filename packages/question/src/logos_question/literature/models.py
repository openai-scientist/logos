"""Literature data models: papers, provenance records and search reports."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Protocol, runtime_checkable

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "upon", "about",
        "through", "using", "based", "towards", "toward", "between", "under", "more", "than",
        "when", "what", "which", "where", "does", "have", "been", "some", "each", "also",
        "much", "very", "learning",
    }
)  # fmt: skip


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def normalise_doi(doi: str) -> str:
    value = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    return value.strip()


def parse_date(value: str) -> date | None:
    """The calendar date of an ISO date or datetime string; None when it is not one."""
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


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

    def last_name(self) -> str:
        parts = self.name.strip().split()
        raw = parts[-1] if parts else "unknown"
        folded = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
        return re.sub(r"[^a-zA-Z]", "", folded).lower() or "unknown"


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
    bib_key: str = ""
    #: ISO publication date when the source gives one (``year`` alone otherwise).
    published: str = ""
    #: True when the source says the work is retracted; False when it says nothing.
    is_retracted: bool = False
    #: What the source's own record says about where the work appeared; empty when it says
    #: nothing. Nothing here is ever guessed.
    volume: str = ""
    issue: str = ""
    pages: str = ""
    #: The source's own publication type, as it words it (``journal-article``, ``preprint``).
    pub_type: str = ""
    #: Where the source says an open-access copy of the work can be read; empty when it says none.
    oa_url: str = ""

    def is_published_by(self, cutoff: date) -> bool:
        """False when the paper is known to be dated after ``cutoff`` (the day itself counts as
        before). A paper with a year only is kept in the cutoff year; one with no date is kept."""
        when = parse_date(self.published)
        if when is not None:
            return when <= cutoff
        return not (self.year and self.year > cutoff.year)

    @property
    def providers(self) -> tuple[str, ...]:
        seen: list[str] = []
        for record in self.source_records:
            if record.provider not in seen:
                seen.append(record.provider)
        return tuple(seen)

    @property
    def cite_key(self) -> str:
        """Citation key; ``lastname<year><keyword>`` unless a unique key was assigned."""
        return self.bib_key or self.derived_cite_key()

    def derived_cite_key(self) -> str:
        last = self.authors[0].last_name() if self.authors else "anon"
        year = str(self.year) if self.year else "0000"
        keyword = ""
        for word in self.title.split():
            cleaned = re.sub(r"[^a-zA-Z]", "", word).lower()
            if len(cleaned) > 3 and cleaned not in _STOPWORDS:
                keyword = cleaned
                break
        return f"{last}{year}{keyword}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": [{"name": a.name, "affiliation": a.affiliation} for a in self.authors],
            "year": self.year,
            "abstract": self.abstract,
            "venue": self.venue,
            "citation_count": self.citation_count,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "url": self.url,
            "cite_key": self.cite_key,
            "published": self.published,
            "is_retracted": self.is_retracted,
            "volume": self.volume,
            "issue": self.issue,
            "pages": self.pages,
            "pub_type": self.pub_type,
            **({"oa_url": self.oa_url} if self.oa_url else {}),
            "source_records": [r.to_dict() for r in self.source_records],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Paper:
        authors = tuple(
            Author(str(a.get("name", "")), str(a.get("affiliation", "")))
            for a in data.get("authors", [])
            if isinstance(a, dict)
        )
        records = tuple(
            SourceRecord(
                provider=str(r.get("provider", "")),
                source_id=str(r.get("source_id", "")),
                url=str(r.get("url", "")),
                retrieved_at=str(r.get("retrieved_at", "")),
                citations=int(r["citations"]) if r.get("citations") is not None else None,
                has_doi=bool(r["has_doi"]) if r.get("has_doi") is not None else None,
                publication_type=str(r.get("publication_type", "")),
                matched_by=str(r.get("matched_by", "")),
            )
            for r in data.get("source_records", [])
            if isinstance(r, dict)
        )
        return cls(
            paper_id=str(data.get("paper_id", "")),
            title=str(data.get("title", "")),
            authors=authors,
            year=int(data.get("year") or 0),
            abstract=str(data.get("abstract", "")),
            venue=str(data.get("venue", "")),
            citation_count=int(data.get("citation_count") or 0),
            doi=str(data.get("doi", "")),
            arxiv_id=str(data.get("arxiv_id", "")),
            url=str(data.get("url", "")),
            source_records=records,
            bib_key=str(data.get("cite_key", "")),
            published=str(data.get("published", "")),
            is_retracted=bool(data.get("is_retracted", False)),
            volume=str(data.get("volume", "")),
            issue=str(data.get("issue", "")),
            pages=str(data.get("pages", "")),
            pub_type=str(data.get("pub_type", "")),
            oa_url=str(data.get("oa_url", "")),
        )


#: What a source's error holds when the search did not ask it because it needs a key and has none.
SKIPPED_NO_KEY = "skipped, no key"


@dataclass
class SourceStats:
    """Per-provider outcome of one search report."""

    requests: int = 0
    papers: int = 0
    errors: list[str] = field(default_factory=list)
    served_from_cache: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "papers": self.papers,
            "errors": list(self.errors),
            "served_from_cache": self.served_from_cache,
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
