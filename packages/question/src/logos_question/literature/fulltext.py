"""An open-access full text, fetched under network guards (ported
unchanged in substance from the old hypothesis stage, where it read cards' full texts).

Only the open-access address a source gave is asked, on any public host: open copies sit in
institutional repositories and publishers' sites far beyond a fixed list. Every request, each
redirect hop too, is checked before it is sent: a host whose name resolves to a private, loopback,
link-local or reserved address, an address in place of a name and a host that cannot be encoded
are refused; ``allowed_hosts``, when given, narrows the hosts further. An ``http`` address a source
gave is asked over ``https``. An address that gives no text says why (``Unread``), and
``read_open`` goes on to the paper's next one. Text that can be read (HTML, XML or plain text) is
used, and a PDF when the caller gives the reader of its platform (``pdf_text``). The whole text is
kept: a paper says what it found in its results, its discussion and its appendices, and the reader
goes through it part by part.

Known limit: the name is resolved by the guard and again by the connection, so a DNS answer that
changes between the two (rebinding) is not caught here."""

from __future__ import annotations

import asyncio
import ipaddress
import re
from collections.abc import Awaitable, Callable, Collection, Iterable
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

#: The most bytes of one response read (a larger one is dropped) and the most seconds one fetch may
#: take with its redirects.
#: characters under which a page holds no paper, nor what one says
SHORTEST = 300
MAX_BYTES, TIMEOUT_SEC = 25_000_000, 30.0
#: How many characters on each side of a found word a place shows.
AROUND = 150

#: where the whole text of an article of PubMed Central is given to programs: its own pages are not
_PMC = re.compile(r"PMC(\d{4,})", re.I)
_PMC_TEXT = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{}/fullTextXML",
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={}&retmode=xml",
)

_READABLE = ("text/html", "application/xhtml+xml", "text/xml", "application/xml", "text/plain")
_PDF = "application/pdf"
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_SKIPPED_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript"})
_BLOCK_TAGS = frozenset({"p", "li", "div", "br", "tr", "td", "th", "sec", "caption"})
#: What leads a heading in the text kept of a page.
HEADING = "## "


class Refused(Exception):
    """A request the guards do not allow."""


class Unread(Exception):  # noqa: N818 - a reason, not an error
    """Why an address gave no PDF; ``page``: the text of the page it gave instead, and ``pdf`` the
    PDF that page names, if any."""

    def __init__(self, why: str, pdf: str = "", page: str = "") -> None:
        super().__init__(why)
        self.pdf, self.page = pdf, page


def _on_allowlist(host: str, allowed: Collection[str]) -> bool:
    return any(host == a or host.endswith("." + a) for a in (h.lower().strip(".") for h in allowed))


def check_request(url: httpx.URL, allowed: Collection[str] | None) -> None:
    """Raise :class:`Refused` unless the request may be sent."""
    host = url.host.lower().strip(".")
    if url.scheme != "https":
        raise Refused(f"scheme {url.scheme!r} is not https")
    if not host:
        raise Refused("no host")
    try:
        host.encode("idna")
    except UnicodeError as exc:
        raise Refused("host cannot be encoded") from exc
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        if host == "localhost" or host.endswith(".localhost"):
            raise Refused("loopback host") from None
    else:
        if not address.is_global:
            raise Refused("private, loopback or link-local address")
        raise Refused("an address, not an allowed host name")
    if allowed is not None and not _on_allowlist(host, allowed):
        raise Refused(f"host {host} is not an allowed open-access host")


async def _addresses(host: str) -> list[str]:
    found = await asyncio.get_running_loop().getaddrinfo(host, 443, type=0)
    return [str(entry[4][0]) for entry in found]


async def check_public(host: str, resolve: Callable[[str], Awaitable[list[str]]]) -> None:
    """Raise :class:`Refused` unless every address ``host`` resolves to is public."""
    try:
        addresses = await resolve(host)
    except OSError as exc:
        raise Refused("host does not resolve") from exc
    if not addresses:
        raise Refused("host does not resolve")
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise Refused("host resolves to a private, loopback or link-local address")


class _Sections(HTMLParser):
    """Splits markup into (heading, text) sections at headings, in document order."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[tuple[str, list[str]]] = [("", [])]
        self._skip = 0
        self._heading: list[str] | None = None
        self._jats = False
        self.pdf = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta" and (named := dict(attrs)).get("name") == "citation_pdf_url":
            self.pdf = named.get("content") or ""
        if tag == "sec":
            self._jats = True
        if tag in _SKIPPED_TAGS:
            self._skip += 1
        elif tag in _HEADING_TAGS or (tag == "title" and self._jats):
            self._heading = []
        elif tag in _BLOCK_TAGS:
            self.sections[-1][1].append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip = max(0, self._skip - 1)
        elif self._heading is not None and (tag in _HEADING_TAGS or tag == "title"):
            self.sections.append((" ".join("".join(self._heading).split()), []))
            self._heading = None
        elif tag in _BLOCK_TAGS:
            self.sections[-1][1].append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        (self._heading if self._heading is not None else self.sections[-1][1]).append(data)


def headed_text(markup: str) -> tuple[str, str]:
    """The text of a page, in order, each part led by its heading (``headings``), and the address
    of the PDF the page names, if any. Whether it is the paper is for its reader to see."""
    parser = _Sections()
    parser.feed(markup)
    parser.close()
    kept = []
    for heading, parts in parser.sections:
        body = re.sub(r"[ \t\r\f\v]+", " ", "".join(parts))
        body = re.sub(r"\s*\n\s*", "\n", body).strip()
        kept.append("\n".join(filter(None, [heading and f"{HEADING}{heading}", body])))
    return "\n\n".join(filter(None, kept)), parser.pdf


def headings(text: str) -> list[str]:
    """The headings of a page read as ``headed_text``; none for a PDF, which marks none."""
    return [line[len(HEADING) :] for line in text.splitlines() if line.startswith(HEADING)]


def places(text: str, words: str) -> list[dict[str, int | str]]:
    """Where ``words`` stand in ``text`` (case and spacing aside): the offset to read from and the
    words around, so a long paper is read where it speaks of them."""
    parts = [re.escape(part) for part in words.split()]
    if not parts:
        return []
    return [
        {
            "start": max(0, m.start() - AROUND),
            "text": " ".join(text[max(0, m.start() - AROUND) : m.end() + AROUND].split()),
        }
        for m in re.finditer(r"\s+".join(parts), text, re.I)
    ]


async def fetch_sections(
    url: str,
    *,
    allowed_hosts: Collection[str] | None = None,
    resolve: Callable[[str], Awaitable[list[str]]] = _addresses,
    max_bytes: int = MAX_BYTES,
    timeout_sec: float = TIMEOUT_SEC,
    transport: httpx.AsyncBaseTransport | None = None,
    pdf_text: Callable[[bytes], Awaitable[str]] | None = None,
) -> str:
    """The text of the PDF at ``url``; ``Unread`` says why there is none and holds the text of a
    page, which may be the paper or only speak of it. ``pdf_text``: the platform's
    reader of a PDF's bytes."""

    async def guard(request: httpx.Request) -> None:
        check_request(request.url, allowed_hosts)
        if allowed_hosts is None:
            await check_public(request.url.host.lower().strip("."), resolve)

    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]

    try:
        async with (
            asyncio.timeout(timeout_sec),
            httpx.AsyncClient(
                transport=transport,
                follow_redirects=True,
                max_redirects=5,
                timeout=timeout_sec,
                event_hooks={"request": [guard]},
                headers={
                    "User-Agent": "logos-question/0.1",
                    "Accept": "text/html,text/xml" + (",application/pdf" if pdf_text else ""),
                },
            ) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code >= 400:
                raise Unread(f"HTTP {response.status_code}")
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            pdf = kind == _PDF and pdf_text is not None
            if kind not in _READABLE and not pdf:
                raise Unread(f"the answer is {kind or 'of no stated type'}, not text")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > max_bytes:
                    raise Unread(f"larger than {max_bytes // 1_000_000} MB")
            if not pdf:
                text = bytes(body).decode(response.encoding or "utf-8", errors="replace")
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise Unread(f"no answer in {timeout_sec:.0f} seconds") from exc
    except (Refused, ValueError) as exc:
        raise Unread(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise Unread(f"the connection failed ({type(exc).__name__})") from exc
    if not pdf:
        page, named = headed_text(text)
        page = page if len(page) >= SHORTEST else ""  # a check for robots, a page a script fills
        why = "a page, not a PDF" if page else "a page with no text"
        raise Unread(why, urljoin(url, named) if named else "", page)
    try:
        found = (await pdf_text(bytes(body))).strip()
    except Exception as exc:  # a broken file is that address's reason, not the search's end
        raise Unread(f"the PDF cannot be opened ({type(exc).__name__})") from exc
    if not found:
        raise Unread("a PDF with no text in it (scanned pages)")
    return found


async def read_open(
    urls: Iterable[str], fetch: Callable[[str], Awaitable[str | None]]
) -> list[tuple[str, str]]:
    """The address and text of the first PDF that opens, one a page names among them; with none,
    of every page that opened, the longest first. ``Unread`` names every address tried, each with
    its own reason."""
    waiting, tried, pages = list(urls), {}, []
    while waiting:
        url = waiting.pop(0)
        if url in tried:
            continue
        if named := _PMC.search(url):
            waiting += [u for one in _PMC_TEXT if (u := one.format(named[1])) not in tried]
        try:
            if text := await fetch(url):
                return [(url, text)]
            tried[url] = "no text"
        except Unread as exc:
            tried[url] = str(exc)
            if exc.page:
                pages.append((url, exc.page))
            if exc.pdf:
                waiting.insert(0, exc.pdf)
    if pages:
        return sorted(pages, key=lambda page: -len(page[1]))
    raise Unread(
        "; ".join(f"{urlsplit(url).netloc or url}: {why}" for url, why in tried.items())
        or "no source gives an open copy"
    )
