"""The methods and results of an open-access full text, fetched under network guards (ported
unchanged in substance from the old hypothesis stage, where it read cards' full texts).

Only the open-access address a source gave is asked, on any public host: open copies sit in
institutional repositories and publishers' sites far beyond a fixed list. Every request, each
redirect hop too, is checked before it is sent: a host whose name resolves to a private, loopback,
link-local or reserved address, an address in place of a name and a host that cannot be encoded
are refused; ``allowed_hosts``, when given, narrows the hosts further. An ``http`` address a source
gave is asked over ``https``. A fetch that fails
for any reason gives nothing. Text that can be read (HTML, XML or plain text) is used, and a PDF
when the caller gives the reader of its platform (``pdf_text``); without one a PDF counts as no
full text. From a PDF's plain text the part from the first methods or results heading to the
references is kept.

Known limit: the name is resolved by the guard and again by the connection, so a DNS answer that
changes between the two (rebinding) is not caught here."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
from collections.abc import Awaitable, Callable, Collection
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

#: Well-known open-access hosts (a host or any subdomain of it), for a caller that narrows the
#: hosts to them.
HOSTS: tuple[str, ...] = (
    "europepmc.org", "ncbi.nlm.nih.gov", "arxiv.org", "biorxiv.org", "medrxiv.org", "plos.org",
    "plosone.org", "frontiersin.org", "mdpi.com", "biomedcentral.com", "springeropen.com",
    "peerj.com", "elifesciences.org", "zenodo.org", "osf.io",
)  # fmt: skip
#: The most bytes of one response read (a larger one is dropped), the most seconds one fetch may
#: take with its redirects, and the most characters of methods and results kept.
MAX_BYTES, TIMEOUT_SEC, MAX_CHARS = 5_000_000, 20.0, 30_000

_READABLE = ("text/html", "application/xhtml+xml", "text/xml", "application/xml", "text/plain")
_PDF = "application/pdf"
#: A line of a PDF's text that ends what a study did and found.
_AFTER = re.compile(r"^\W*(\d+\.?\s*)?(references|bibliography|acknowledge?ments?)\b", re.I)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_SKIPPED_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript"})
_BLOCK_TAGS = frozenset({"p", "li", "div", "br", "tr", "td", "th", "sec", "caption"})
#: The headings whose sections carry what a study did and found.
_WANTED = re.compile(
    r"\b(methods?|methodology|materials?|participants?|procedure|measures?|data analysis|"
    r"statistical analysis|results?|findings)\b",
    re.I,
)


class Refused(Exception):
    """A request the guards do not allow."""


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

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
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


def methods_and_results(markup: str, max_chars: int) -> str:
    """The text under the headings that name methods or results, each led by its heading, cut at
    ``max_chars``. Empty when the text has no such heading: it is then not read as a full text."""
    parser = _Sections()
    parser.feed(markup)
    parser.close()
    kept = []
    for heading, parts in parser.sections:
        body = re.sub(r"[ \t\r\f\v]+", " ", "".join(parts))
        body = re.sub(r"\s*\n\s*", "\n", body).strip()
        if heading and body and _WANTED.search(heading):
            kept.append(f"{heading}\n{body}")
    return "\n\n".join(kept)[:max_chars].strip()


def plain_sections(text: str, max_chars: int) -> str:
    """From a PDF's plain text: the lines from the first short line that names methods or results
    up to the references, cut at ``max_chars``. Empty when no such heading is found."""
    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if len(line.strip()) <= 60 and _WANTED.search(line)),
        None,
    )
    if start is None:
        return ""
    kept = []
    for line in lines[start:]:
        if kept and _AFTER.match(line.strip()):
            break
        kept.append(line)
    return "\n".join(kept)[:max_chars].strip()


async def fetch_sections(
    url: str,
    *,
    allowed_hosts: Collection[str] | None = None,
    resolve: Callable[[str], Awaitable[list[str]]] = _addresses,
    max_bytes: int = MAX_BYTES,
    timeout_sec: float = TIMEOUT_SEC,
    max_chars: int = MAX_CHARS,
    transport: httpx.AsyncBaseTransport | None = None,
    pdf_text: Callable[[bytes], Awaitable[str]] | None = None,
) -> str | None:
    """The methods and results text at ``url``, or None when a guard refused a request, the
    fetch failed or ran over the cap, the answer is not readable text (a PDF without
    ``pdf_text``, the platform's reader of a PDF's bytes), or no section is named methods or
    results."""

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
                return None
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            pdf = kind == _PDF and pdf_text is not None
            if kind not in _READABLE and not pdf:
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > max_bytes:
                    return None
            if not pdf:
                text = bytes(body).decode(response.encoding or "utf-8", errors="replace")
    except (Refused, httpx.HTTPError, TimeoutError, ValueError) as exc:
        logger.info("full text not read from %s: %s", urlsplit(url).netloc, type(exc).__name__)
        return None
    if pdf:
        return plain_sections(await pdf_text(bytes(body)), max_chars) or None
    return methods_and_results(text, max_chars) or None
