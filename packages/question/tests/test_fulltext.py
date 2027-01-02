"""The full-text fetch, ported from the old stage with its tests: no request reaches a host the
guards refuse (redirect hops included), and an allowed host gives the paper's text."""

import httpx
import pytest

from logos_question.literature import fulltext
from logos_question.literature.fulltext import (
    Refused,
    Unread,
    check_request,
    fetch_sections,
    read_open,
)

ALLOWED = ["europepmc.org", "arxiv.org"]
PAGE = """<html><head><title>A study</title><script>var secret = 1;</script></head><body>
<nav>Home Login</nav>
<h2>Introduction</h2><p>Remote work is common.</p>
<h2>Methods</h2><p>We recruited 412 students in 2022 and measured study time.</p>
<h2>Results</h2><p>Study time was associated with higher grades (r = 0.31).</p>
<h2>Discussion</h2><p>Limits are many. The students chose for themselves whether to stay at home,
and those who did had more hours free, so the grades may follow the hours and not the place.</p>
</body></html>"""
HTML = {"content-type": "text/html; charset=utf-8"}


async def fetch(handler, url="https://europepmc.org/article/1", **kw):
    seen: list[str] = []

    def spy(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return handler(request)

    try:
        text = await fetch_sections(
            url,
            allowed_hosts=kw.pop("allowed", ALLOWED),
            resolve=kw.pop("resolve", _no_dns),
            max_bytes=kw.pop("max_bytes", 1_000_000),
            timeout_sec=5,
            transport=httpx.MockTransport(spy),
            pdf_text=kw.pop("pdf_text", None),
        )
    except Unread as answer:
        text = answer.page or None
    return text, seen


async def _no_dns(host: str) -> list[str]:
    raise AssertionError(f"an allowlist never resolves {host}")


def page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=PAGE, headers=HTML)


async def test_a_page_that_checks_for_robots_is_no_text():
    def check(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<p>Checking your browser first</p>", headers=HTML)

    assert (await fetch(check))[0] is None


async def test_an_allowed_host_gives_the_whole_paper_without_the_page_around_it():
    text, seen = await fetch(page)
    assert seen == ["europepmc.org"]
    assert text is not None
    assert "412 students" in text and "r = 0.31" in text
    assert "Remote work is common" in text and "Limits are many" in text
    assert "secret" not in text and "Login" not in text


@pytest.mark.parametrize(
    "target",
    [
        "http://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/page",
        "https://europepmc.org.evil.example.com/page",
        "https://" + "a" * 70 + ".europepmc.org/page",
    ],
)
async def test_a_redirect_to_a_refused_host_is_never_requested(target: str):
    def hop(request: httpx.Request) -> httpx.Response:
        if request.url.host == "europepmc.org":
            return httpx.Response(302, headers={"location": target})
        return page(request)

    text, seen = await fetch(hop)
    assert text is None
    assert seen == ["europepmc.org"], "the refused hop must not reach the transport"


@pytest.mark.parametrize(
    ("url", "why"),
    [
        ("https://169.254.169.254/latest/meta-data/", "private, loopback or link-local"),
        ("https://10.0.0.5/internal", "private, loopback or link-local"),
        ("https://[::1]/", "private, loopback or link-local"),
        ("https://localhost/admin", "loopback host"),
        ("https://93.184.216.34/paper", "an address, not an allowed host name"),
        ("https://" + "a" * 70 + ".example.edu/paper", "cannot be encoded"),
    ],
)
def test_without_an_allowlist_an_address_or_an_unusable_name_is_refused(url: str, why: str):
    with pytest.raises(Refused, match=why):
        check_request(httpx.URL(url), None)


async def test_a_response_over_the_size_cap_is_dropped_not_truncated():
    text, _ = await fetch(page, max_bytes=100)
    assert text is None


PDF_TEXT = """A study of work
Abstract
Students who work report lower grades.
1. Introduction
Work is common.
2. Methods
We followed 412 students for a year.
3. Results
Working 20 hours a week went with 0.3 points lower grades.
References
Smith 2020."""


async def test_a_pdf_is_read_by_the_platform_reader_whole():
    read: list[bytes] = []

    async def reader(data: bytes) -> str:
        read.append(data)
        return PDF_TEXT

    def pdf(request: httpx.Request) -> httpx.Response:
        assert "application/pdf" in request.headers["accept"]
        return httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})

    text, _ = await fetch(pdf, url="https://arxiv.org/pdf/2401.00001", pdf_text=reader)
    assert read == [b"%PDF-1.7"]
    assert text == PDF_TEXT


def _dns(table: dict[str, list[str]]):
    async def resolve(host: str) -> list[str]:
        return table[host]

    return resolve


async def test_without_an_allowlist_a_name_resolving_inside_is_never_requested():
    resolve = _dns(
        {"repository.example.edu": ["93.184.216.34"], "inside.example.com": ["10.0.0.5"]}
    )

    def hop(request: httpx.Request) -> httpx.Response:
        if request.url.host == "repository.example.edu":
            return httpx.Response(302, headers={"location": "https://inside.example.com/a"})
        return page(request)

    text, seen = await fetch(
        hop, url="https://repository.example.edu/paper", allowed=None, resolve=resolve
    )
    assert text is None and seen == ["repository.example.edu"]
    assert (await fetch(page, url="https://inside.example.com/a", allowed=None,
                        resolve=resolve)) == (None, [])  # fmt: skip


async def test_every_open_address_is_tried_and_the_pdf_a_page_names_is_followed():
    async def one(url: str) -> str | None:
        if url == "https://b.org/page":
            raise Unread("a page", pdf="https://b.org/paper.pdf", page="About the paper")
        if url == "https://d.org/page":
            raise Unread("a page", pdf="https://d.org/gone.pdf", page="The paper")
        if url == "https://b.org/paper.pdf":
            return "Methods"
        raise Unread("HTTP 403")

    assert await read_open(["https://a.org/x.pdf", "https://b.org/page"], one) == [
        ("https://b.org/paper.pdf", "Methods")]  # fmt: skip
    # the page itself when the PDF it names gives nothing
    assert await read_open(["https://d.org/page"], one) == [("https://d.org/page", "The paper")]
    with pytest.raises(Unread, match="a.org: HTTP 403; c.org: HTTP 403"):
        await read_open(["https://a.org/x.pdf", "https://c.org/y"], one)
    with pytest.raises(Unread, match="no source gives an open copy"):
        await read_open([], one)


async def test_an_article_of_pubmed_central_is_read_where_programs_are_let_in():
    asked = []

    async def shut(url: str) -> str:
        asked.append(url)
        if "efetch" in url:
            raise fulltext.Unread("a page, not a PDF", page="the whole article")
        raise fulltext.Unread("a page with no text")

    page = "https://pmc.ncbi.nlm.nih.gov/articles/PMC2698939/"
    ((url, text),) = await fulltext.read_open([page], shut)
    assert text == "the whole article" and url.endswith("db=pmc&id=2698939&retmode=xml")
    assert len(asked) == len(set(asked)) == 3
