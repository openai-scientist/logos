"""The references of the research case, checked against the sources that publish them.

Each reference the researcher gave (a DOI, an arXiv id, a URL or a title) is looked up: a DOI at
Crossref, else at DataCite (datasets, software, Zenodo); an arXiv id at DataCite, which registers
every arXiv paper, else at arXiv itself; anything else by
its title at OpenAlex, then at Crossref. The record the
source returns gives the bibliography entry; the researcher's note says what the paper is cited
for. A reference no source confirms is quarantined: the paper never cites it.
"""

from __future__ import annotations

import contextlib
import html
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import quote

import httpx
from logos_contract import Reference
from pydantic import BaseModel

CROSSREF = "https://api.crossref.org/works/"
CROSSREF_SEARCH = "https://api.crossref.org/works"
DATACITE = "https://api.datacite.org/dois/"
ARXIV = "https://export.arxiv.org/api/query"
ARXIV_DOI = "10.48550/arxiv."
OPENALEX = "https://api.openalex.org/works"
#: Crossref's kinds of update that withdraw a work.
WITHDRAWN = ("retraction", "withdrawal", "removal")
#: Where a copy is kept rather than published.
REPOSITORY = re.compile(
    r"\b(repositor\w*|research portal|zenodo|figshare|institutional|e-?prints?|digital commons|"
    r"open science framework|osf|hal|arxiv|ssrn|biorxiv|medrxiv|research ?gate)\b",
    re.I,
)
PREPRINT = re.compile(r"\b(arxiv|ssrn|biorxiv|medrxiv|zenodo|preprint)\b", re.I)
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_ID = re.compile(r"(?:arxiv(?:\.org/(?:abs|pdf)/|:)\s*)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
# A DOI may hold "<" and ">" (10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2).
DOI = re.compile(r"\b(10\.\d{4,9}/\S+)", re.I)
URL = re.compile(r"https?://\S+")
#: An abstract kept whole: its findings often come last, where a card's atoms are quoted.
ABSTRACT_CHARS = 5000
#: The services a reference is looked up at, by the host that answers.
SERVICES = {
    "api.crossref.org": "Crossref",
    "api.datacite.org": "DataCite",
    "export.arxiv.org": "arXiv",
    "api.openalex.org": "OpenAlex",
}

Status = Literal["verified", "quarantined", "unresolved"]


class Source(BaseModel):
    key: str = ""  # the citation key, set once every source is known
    citation: str  # as the researcher gave it
    note: str
    status: Status
    reason: str = ""  # why it is quarantined or unresolved
    via: str = ""  # crossref, arxiv or openalex
    kind: Literal["article", "inproceedings", "book", "misc"] = "misc"
    title: str = ""
    authors: list[str] = []  # "Family, Given"
    year: int | None = None
    venue: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    publisher: str = ""
    doi: str = ""
    url: str = ""
    arxiv: str = ""
    abstract: str = ""
    #: What the authors should know of the source: a correction, a venue that is a repository.
    flags: list[str] = []
    #: The preprint or archived copy this published version replaced.
    replaced_from: str = ""
    #: The published version Crossref says a preprint became.
    preprint_of: str = ""
    #: The literature card of the hypothesis stage this source is the paper of.
    card_id: str = ""
    #: The source's own sentences that the card's atoms rest on: all a citing sentence may say.
    quotes: list[str] = []

    @property
    def unreadable(self) -> bool:
        """Verified, but the run has none of its words (no abstract, no quoted sentence): the
        paper may list it among the studies of its topic and say nothing it found."""
        return not self.abstract.strip() and not self.quotes


Fetch = Callable[[str, dict[str, str]], httpx.Response]


#: From how many authors a citation names only the first, "et al." (the author-year default).
ET_AL_FROM = 3


def short_authors(source: Source) -> str:
    """How a citation names a source's authors: one name, two joined by "and", or the first
    and "et al." from three."""
    families = [a.split(",")[0].strip() for a in source.authors] or [source.title.split(":")[0]]
    if len(families) >= ET_AL_FROM:
        return f"{families[0]} et al."
    return " and ".join(families)


#: Statuses a lookup service answers when it is busy: the request is sent again after a wait.
BUSY = (429, 503)
#: Times a busy answer is asked again, and the longest wait between two tries, in seconds.
RETRIES = 3
MAX_WAIT = 8.0


def http_fetch(client: httpx.Client, sleep: Callable[[float], None] = time.sleep) -> Fetch:
    """A GET that asks a busy service again: after the wait its Retry-After header gives, else
    after 1, 2 then 4 seconds, never longer than ``MAX_WAIT``. The last answer stands."""

    def fetch(url: str, params: dict[str, str]) -> httpx.Response:
        response = client.get(url, params=params)
        for attempt in range(RETRIES):
            if response.status_code not in BUSY:
                break
            sleep(min(_retry_after(response) or 2.0**attempt, MAX_WAIT))
            response = client.get(url, params=params)
        return response

    return fetch


#: A lookup that failed because the service was busy or did not answer, not because the work
#: is unknown: it is looked up once more, after a pause, when the others are done.
BUSY_FAILURE = re.compile(
    r"HTTP (?:429|503)\b|did not answer the lookup in time|could not be reached", re.I
)
#: The pauses, in seconds, before each round in which the busy lookups are asked again: a service
#: that is down for a few minutes is waited out, longer each round.
BUSY_PAUSES = (30.0, 60.0, 120.0)


def busy_lookups(found: list[Source]) -> list[int]:
    """The sources a busy or unreachable service left unresolved, by position."""
    return [
        i
        for i, s in enumerate(found)
        if s.status == "unresolved" and BUSY_FAILURE.search(s.reason or "")
    ]


def looked_up_again(
    found: list[Source],
    refs: list[Reference],
    look: Callable[[Reference], Source],
    sleep: Callable[[float], None] = time.sleep,
    pauses: tuple[float, ...] = BUSY_PAUSES,
) -> list[Source]:
    """The sources with each lookup a busy service failed asked again, one round after each of
    ``pauses`` while any is still left: a reference left unresolved by a rate limit or an outage
    was dropped from the paper, though the service knows it. What fails every round stays
    unresolved, never invented. ``refs``: the reference each source was looked up from, in
    order."""
    out = list(found)
    for pause in pauses:
        busy = busy_lookups(out)
        if not busy:
            break
        sleep(pause)
        for i in busy:
            out[i] = look(refs[i]).model_copy(update={"card_id": out[i].card_id})
    return out


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After", "")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None  # a date, or nothing: the backoff decides


def _plain(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    return re.sub(r"\s+", " ", text).strip()


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def doi_of(citation: str) -> str | None:
    """The DOI in a citation, without trailing punctuation or an unbalanced closing bracket."""
    match = DOI.search(citation)
    if not match:
        return None
    doi = match[1].rstrip(".,;")
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1].rstrip(".,;")
    return doi.lower()


def _crossref(ref: Reference, doi: str, fetch: Fetch, mailto: str) -> Source:
    params = {"mailto": mailto} if mailto else {}
    response = fetch(CROSSREF + quote(doi, safe="/()<>:;"), params)
    if response.status_code == 404:
        return _datacite(ref, doi, fetch)
    response.raise_for_status()
    return _from_crossref(ref, response.json()["message"], doi)


def _datacite(ref: Reference, doi: str, fetch: Fetch) -> Source:
    response = fetch(DATACITE + quote(doi, safe="/()<>:;"), {})
    if response.status_code == 404:
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="quarantined",
            reason=f"the DOI {doi} is registered neither at Crossref nor at DataCite",
            doi=doi,
        )
    response.raise_for_status()
    a = response.json()["data"]["attributes"]
    names = [
        f"{c.get('familyName', '').strip()}, {c.get('givenName', '').strip()}".strip(", ")
        if c.get("familyName")
        else c.get("name", "")
        for c in a.get("creators", [])
    ]
    abstracts = [
        d.get("description", "")
        for d in a.get("descriptions", [])
        if d.get("descriptionType") == "Abstract"
    ]
    kind = (a.get("types") or {}).get("resourceTypeGeneral")
    return Source(
        citation=ref.citation,
        note=ref.note,
        status="verified",
        via="datacite",
        kind="article" if kind == "JournalArticle" else "misc",
        title=_plain(((a.get("titles") or [{}])[0]).get("title", "")),
        authors=[n for n in names if n],
        year=a.get("publicationYear"),
        venue=_plain(a.get("publisher") or ""),
        publisher=_plain(a.get("publisher") or ""),
        doi=doi,
        url=f"https://doi.org/{doi}",
        abstract=_plain(abstracts[0] if abstracts else "")[:ABSTRACT_CHARS],
    )


def _from_crossref(ref: Reference, work: dict[str, Any], doi: str) -> Source:
    kinds = {
        "journal-article": "article",
        "proceedings-article": "inproceedings",
        "book": "book",
        "monograph": "book",
        "book-chapter": "inproceedings",
    }
    issued = (work.get("issued") or work.get("published") or {}).get("date-parts") or [[None]]
    container = work.get("container-title") or []
    updates = [u for u in work.get("updated-by") or [] if isinstance(u, dict)]
    pulled = [u for u in updates if u.get("type") in WITHDRAWN]
    if pulled:
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="quarantined",
            reason=f"{pulled[0].get('type')} published ({pulled[0].get('DOI', 'no DOI')}): a "
            "retracted work is never cited",
            doi=doi,
        )
    published = [
        r.get("id", "")
        for r in (work.get("relation") or {}).get("is-preprint-of", [])
        if r.get("id-type") == "doi"
    ]
    return Source(
        citation=ref.citation,
        note=ref.note,
        status="verified",
        flags=[
            f"{u.get('type', 'update').replace('_', ' ')} published ({u.get('DOI', 'no DOI')}): "
            "read it before citing"
            for u in updates
        ],
        preprint_of=published[0] if published else "",
        via="crossref",
        kind=kinds.get(work.get("type", ""), "misc"),  # type: ignore[arg-type]
        title=_plain((work.get("title") or [""])[0]),
        authors=_crossref_authors(work.get("author", [])),
        year=issued[0][0],
        venue=_plain(container[0]) if container else "",
        volume=str(work.get("volume", "")),
        issue=str(work.get("issue", "")),
        pages=str(work.get("page", "")).replace("-", "--"),
        publisher=_plain(work.get("publisher", "")),
        doi=doi,
        url=f"https://doi.org/{doi}",
        abstract=_plain(work.get("abstract", ""))[:ABSTRACT_CHARS],
    )


def _cased(name: str) -> str:
    """A name an old deposit holds in capitals ("PRENTICE", "R. L.") as a reader writes it: words
    of four letters or more are lowered after their first; initials and short names stay."""
    return re.sub(r"[^\W\d_]{4,}", lambda m: m[0].capitalize() if m[0].isupper() else m[0], name)


#: The particle of a surname that a deposit left at the end of the given name (given "Andrea
#: Dal", family "Pozzolo"): only forms that are no given name themselves, so that "Le", "Di" or
#: a Vietnamese "Van" stay where the deposit put them.
PARTICLE = re.compile(
    r"\s+((?:dal|dalla|della|dello|vanden|vander|von(?:\s+de[nr])?|van\s+de[nr]?))$", re.I
)


def _whole_family(family: str, given: str) -> tuple[str, str]:
    """A family name with its particle back before it ("Dal Pozzolo, Andrea")."""
    found = PARTICLE.search(given)
    return (f"{found[1]} {family}", given[: found.start()]) if found else (family, given)


def _crossref_authors(authors: list[dict[str, Any]]) -> list[str]:
    """Each author as "Family, Given". Some deposits put every whole name in "given" and copy
    one of them into "family" (given "Reza Malekian", family "Jessica Quach"): a family that is
    some author's whole given name marks such a record, and each name is then read from its
    given, its last word the family."""
    named = [
        _whole_family(_cased(a.get("family", "").strip()), _cased(a.get("given", "").strip()))
        for a in authors
        if a.get("family")
    ]
    givens = {g for _, g in named}
    if any(" " in f and f in givens for f, _ in named):
        return [
            f"{g.rsplit(' ', 1)[-1]}, {g.rsplit(' ', 1)[0]}"
            if " " in g
            else f"{f}, {g}".strip(", ")
            for f, g in named
        ]
    return [f"{f}, {g}".strip(", ") for f, g in named]


def _arxiv(ref: Reference, arxiv_id: str, fetch: Fetch) -> Source:
    """An arXiv paper by its DOI at DataCite; the arXiv API limits how often it may be called, so
    it is asked only when DataCite cannot answer."""
    try:
        found = _datacite(ref, f"{ARXIV_DOI}{arxiv_id}", fetch)
    except (httpx.HTTPError, ValueError, KeyError):
        found = None
    if found is not None and found.status == "verified":
        return found.model_copy(update={"via": "arxiv", "venue": "arXiv", "arxiv": arxiv_id})
    return _arxiv_api(ref, arxiv_id, fetch)


def _arxiv_api(ref: Reference, arxiv_id: str, fetch: Fetch) -> Source:
    response = fetch(ARXIV, {"id_list": arxiv_id})
    response.raise_for_status()
    entry = ET.fromstring(response.text).find(f"{ATOM}entry")
    title = entry.findtext(f"{ATOM}title") if entry is not None else None
    if entry is None or not title or entry.findtext(f"{ATOM}id", "").endswith("api/errors"):
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="quarantined",
            reason=f"arXiv has no paper {arxiv_id}",
            arxiv=arxiv_id,
        )
    authors = []
    for a in entry.findall(f"{ATOM}author"):
        name = (a.findtext(f"{ATOM}name") or "").strip()
        given, _, family = name.rpartition(" ")
        authors.append(f"{family}, {given}".strip(", "))
    published = entry.findtext(f"{ATOM}published") or ""
    return Source(
        citation=ref.citation,
        note=ref.note,
        status="verified",
        via="arxiv",
        kind="misc",
        title=_plain(title),
        authors=authors,
        year=int(published[:4]) if published[:4].isdigit() else None,
        venue="arXiv",
        url=f"https://arxiv.org/abs/{arxiv_id}",
        arxiv=arxiv_id,
        abstract=_plain(entry.findtext(f"{ATOM}summary") or "")[:ABSTRACT_CHARS],
    )


def _abstract_of(work: dict[str, Any]) -> str:
    index = work.get("abstract_inverted_index") or {}
    words = sorted((pos, word) for word, positions in index.items() for pos in positions)
    return " ".join(w for _, w in words)[:ABSTRACT_CHARS]


def title_of(citation: str) -> str:
    """The title in a citation written as "Authors (year). Title. Where", or the whole citation."""
    rest = URL.sub(" ", citation)
    rest = re.sub(r"^.*?\(\d{4}[a-z]?\)\.?\s*", "", rest, count=1) or rest
    return re.split(r"\.\s+", rest.strip(), maxsplit=1)[0].strip(" .,;")


def _matches(found: str, citation: str) -> bool:
    """The title the source holds must appear in the citation as given."""
    return len(_norm(found)) >= 12 and _norm(found) in _norm(citation)


def _search_text(title: str) -> str:
    """The title as the value of an OpenAlex ``title.search`` filter. The filter reads ``*`` and
    ``?`` as wildcards (a title that ends "grades?" is refused with HTTP 400), ``,`` ``|`` and
    ``:`` as the filter's own syntax, and refuses an empty value, so only words, digits, hyphens
    and apostrophes stay."""
    return re.sub(r"[^\w\s'-]|_", " ", title).strip()[:300]


def _openalex(ref: Reference, fetch: Fetch, mailto: str) -> Source:
    text = " ".join(_search_text(title_of(ref.citation)).split())
    if not text:
        return _crossref_search(ref, fetch, mailto)  # no title to ask OpenAlex for
    params = {"filter": "title.search:" + text, "per-page": "5"}
    if mailto:
        params["mailto"] = mailto
    try:
        response = fetch(OPENALEX, params)
        response.raise_for_status()
        results = response.json().get("results", [])
    except (httpx.HTTPError, ValueError) as exc:
        # OpenAlex busy or down: the same title is searched at Crossref. When Crossref has no
        # record either, the reference stays unresolved: OpenAlex never answered, so nothing
        # shows that the work does not exist.
        found = _crossref_search(ref, fetch, mailto)
        if found.status == "verified":
            return found
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="unresolved",
            reason=f"{_failure(exc)}, and Crossref has no record whose title appears in the "
            "citation",
        )
    for work in results:
        title = work.get("display_name") or work.get("title") or ""
        if not _matches(title, ref.citation):
            continue
        location = work.get("primary_location") or {}
        venue = ((location.get("source") or {}).get("display_name")) or ""
        biblio = work.get("biblio") or {}
        pages = "--".join(p for p in (biblio.get("first_page"), biblio.get("last_page")) if p)
        doi = (work.get("doi") or "").removeprefix("https://doi.org/")
        url_match = URL.search(ref.citation)
        kinds = {"article": "article", "book": "book", "proceedings-article": "inproceedings"}
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="verified",
            via="openalex",
            kind=kinds.get(work.get("type", ""), "misc"),  # type: ignore[arg-type]
            title=_plain(title),
            authors=[
                _family_first(a["author"]["display_name"])
                for a in work.get("authorships", [])
                if (a.get("author") or {}).get("display_name")
            ],
            year=work.get("publication_year"),
            venue=_plain(venue),
            volume=str(biblio.get("volume") or ""),
            issue=str(biblio.get("issue") or ""),
            pages=pages,
            doi=doi,
            url=url_match[0].rstrip(".,;)")
            if url_match
            else (f"https://doi.org/{doi}" if doi else ""),
            abstract=_abstract_of(work),
        )
    return _crossref_search(ref, fetch, mailto)


def _crossref_search(ref: Reference, fetch: Fetch, mailto: str) -> Source:
    params = {"query.bibliographic": ref.citation[:300], "rows": "5"}
    if mailto:
        params["mailto"] = mailto
    response = fetch(CROSSREF_SEARCH, params)
    response.raise_for_status()
    for work in (response.json().get("message") or {}).get("items", []):
        if _matches(_plain((work.get("title") or [""])[0]), ref.citation):
            found = _from_crossref(ref, work, (work.get("DOI") or "").lower())
            url = URL.search(ref.citation)
            return found.model_copy(update={"url": url[0].rstrip(".,;)")}) if url else found
    return Source(
        citation=ref.citation,
        note=ref.note,
        status="quarantined",
        reason="no OpenAlex or Crossref record whose title appears in the citation",
    )


def _family_first(name: str) -> str:
    name = name.strip()
    if " " not in name:
        # Some records give a name as family and given name run together ("PedregosaFabian",
        # "DuchesnayÉdouard"): one lower-to-upper turn inside one word is where they meet.
        turns = [i for i in range(1, len(name)) if name[i].isupper() and name[i - 1].islower()]
        if len(turns) == 1:
            return f"{name[: turns[0]]}, {name[turns[0] :]}"
    given, _, family = name.rpartition(" ")
    return f"{family}, {given}".strip(", ")


def _with_abstract(found: Source, fetch: Fetch, mailto: str) -> Source:
    """Many publishers deposit no abstract at Crossref; OpenAlex often holds it under the same
    DOI. Without it the run has none of the work's words and may only list it. A failed lookup
    leaves the source as Crossref verified it."""
    if found.status != "verified" or found.abstract.strip() or not found.doi:
        return found
    try:
        response = fetch(f"{OPENALEX}/doi:{found.doi}", {"mailto": mailto} if mailto else {})
        work = response.json() if response.status_code == 200 else {}
    except (httpx.HTTPError, ValueError, KeyError):
        return found
    abstract = _plain(_abstract_of(work)) if isinstance(work, dict) else ""
    return found.model_copy(update={"abstract": abstract}) if abstract else found


def _published(ref: Reference, found: Source, fetch: Fetch, mailto: str) -> Source:
    """The version of record of a preprint or archived copy, when Crossref or OpenAlex knows it;
    else the source as found, flagged for the authors when its venue is a repository."""
    target = found.preprint_of
    if (
        not target
        and found.doi
        and (PREPRINT.search(found.venue or found.publisher) or found.via in ("arxiv", "datacite"))
    ):
        try:
            response = fetch(f"{OPENALEX}/doi:{found.doi}", {"mailto": mailto} if mailto else {})
            work = response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, ValueError, KeyError):
            work = {}  # no version of record known: the copy stands, flagged below
        doi = str(work.get("doi") or "").removeprefix("https://doi.org/").lower()
        kind = ((work.get("primary_location") or {}).get("source") or {}).get("type")
        if doi and doi != found.doi.lower() and kind in ("journal", "conference"):
            target = doi
    if target:
        try:
            better = _crossref(ref, target, fetch, mailto)
        except (httpx.HTTPError, ValueError, KeyError):
            better = None
        if better is not None and better.status == "verified":
            return better.model_copy(update={"replaced_from": found.doi or found.url})
    if found.venue and REPOSITORY.search(found.venue):
        return found.model_copy(
            update={
                "flags": [
                    *found.flags,
                    f"venue_unverified: “{found.venue}” is a repository; the authors give where "
                    "the work was published",
                ]
            }
        )
    return found


def resolve(ref: Reference, fetch: Fetch, mailto: str = "") -> Source:
    """Look one reference up. A network failure leaves it unresolved, never invented. A preprint
    or an archived copy is replaced by its published version when one is known; a retracted
    work is quarantined."""
    try:
        doi = doi_of(ref.citation)
        if doi:
            found = _with_abstract(_crossref(ref, doi, fetch, mailto), fetch, mailto)
        else:
            arxiv = ARXIV_ID.search(ref.citation)
            found = _arxiv(ref, arxiv[1], fetch) if arxiv else _openalex(ref, fetch, mailto)
        return _published(ref, found, fetch, mailto) if found.status == "verified" else found
    except (httpx.HTTPError, ValueError, KeyError, ET.ParseError) as exc:
        return Source(
            citation=ref.citation,
            note=ref.note,
            status="unresolved",
            reason=_failure(exc),
        )


def _failure(exc: Exception) -> str:
    """Why a lookup failed, in words a reader follows: which service, and how it failed, with the
    status code it answered."""
    service = "the lookup service"
    # An error raised without its request has none to name the service by.
    with contextlib.suppress(RuntimeError):
        if isinstance(exc, httpx.HTTPError):
            service = SERVICES.get(exc.request.url.host, service)
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{service} answered the lookup with an error, HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return f"{service} did not answer the lookup in time"
    if isinstance(exc, httpx.TransportError):
        return f"{service} could not be reached"
    return f"the answer of {service} could not be read"


def assign_keys(sources: list[Source]) -> list[Source]:
    """Citation keys from the first author's family name and the year: ``kapoor2023``,
    ``kapoor2023b`` for a second one. Unverified sources get ``ref<n>``."""
    used: set[str] = set()
    out = []
    for i, s in enumerate(sources, start=1):
        if s.status != "verified":
            out.append(s.model_copy(update={"key": f"ref{i}"}))
            continue
        family = s.authors[0].split(",")[0] if s.authors else (s.title.split() or ["anon"])[0]
        base = (_norm(family).replace(" ", "") or "anon") + str(s.year or "")
        key, n = base, 1
        while key in used:
            n += 1
            key = base + "abcdefghijklmnopqrstuvwxyz"[n - 1]
        used.add(key)
        out.append(s.model_copy(update={"key": key}))
    return out


def once_each(sources: list[Source]) -> list[Source]:
    """Each work once, by its DOI: a card whose first lookup failed is found again only after the
    reference it shares its paper with was taken, and the paper listed one work both as cited and
    as a source it does not cite. The first one stays and takes the other's card."""
    out: list[Source] = []
    for s in sources:
        doi = s.doi.lower() if s.status == "verified" else ""
        held = [x for x in out if doi and x.status == "verified" and x.doi.lower() == doi]
        same = held[0] if held else None
        if same is None:
            out.append(s)
        elif s.card_id and not same.card_id:
            out[out.index(same)] = same.model_copy(update={"card_id": s.card_id})
    return out


def verified(sources: list[Source]) -> list[Source]:
    return [s for s in sources if s.status == "verified"]


def names_source(citation: str, s: Source) -> bool:
    """A data citation ("Realinho et al., 2022") names this source: same first author and
    year."""
    head = citation.split(" ")[0].strip(",").lower()
    first = (s.authors[0] if s.authors else "").split(",")[0].split(" ")[-1].lower()
    # The year as the record resolved it, or as the researcher cited it (a reprint's record may
    # carry a later year than the edition cited: Efron and Tibshirani, 1993, resolved as 1994).
    years = {str(s.year)} if s.year else set()
    years |= set(re.findall(r"\b(?:19|20)\d{2}\b", s.citation or ""))
    return bool(head) and first == head and any(y in citation for y in years)


def data_sources(citations: list[str], sources: list[Source]) -> list[Source]:
    """The sources that describe the data the study used, as its data citations name them."""
    return [s for s in sources if any(names_source(c, s) for c in citations)]
