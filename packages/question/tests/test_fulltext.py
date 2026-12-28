"""The full-text fetch, ported from the old stage with its tests: no request reaches a host the
guards refuse (redirect hops included), and an allowed host gives the paper's text."""

import httpx
import pytest

from logos_question.literature.fulltext import (
    Refused,
    Unread,
    check_request,
    fetch_sections,
    headings,
    read_open,
)

ALLOWED = ["europepmc.org", "arxiv.org"]
PAGE = """<html><head><title>A study</title><script>var secret = 1;</script></head><body>
<nav>Home Login</nav>
<h2>Introduction</h2><p>Remote work is common.</p>
<h2>Methods</h2><p>We recruited 412 students in 2022 and measured study time.</p>
<h2>Results</h2><p>Study time was associated with higher grades (r = 0.31).</p>
<h2>Discussion</h2><p>Limits are many.</p></body></html>"""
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


async def test_an_allowed_host_gives_the_whole_paper_without_the_page_around_it():
    text, seen = await fetch(page)
    assert seen == ["europepmc.org"]
    assert text is not None
    assert "412 students" in text and "r = 0.31" in text
    assert "Remote work is common" in text and "Limits are many" in text
    assert "secret" not in text and "Login" not in text


async def test_a_paper_in_any_language_is_read_with_its_headings():
    markup = "<p>Tóm lược.</p><h2>Kết quả</h2><p>Điểm giảm 0,3.</p><h2>Kết luận</h2>"
    answer = httpx.Response(200, text=markup, headers=HTML)
    text, _ = await fetch(lambda _: answer)
    assert "Tóm lược." in text and "Điểm giảm 0,3." in text
    assert headings(text) == ["Kết quả", "Kết luận"]


async def test_a_redirect_between_allowed_hosts_is_followed():
    def hop(request: httpx.Request) -> httpx.Response:
        if request.url.host == "europepmc.org":
            return httpx.Response(302, headers={"location": "https://arxiv.org/html/1"})
        return page(request)

    text, seen = await fetch(hop)
    assert seen == ["europepmc.org", "arxiv.org"] and text is not None


@pytest.mark.parametrize(
    "target",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/health",
        "https://10.0.0.5/internal",
        "https://[::1]/",
        "https://localhost/admin",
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
    "url",
    ["https://evil.example.com/a", "https://127.0.0.1/a"],
)
async def test_a_first_request_off_the_allowlist_is_refused(url: str):
    text, seen = await fetch(page, url=url)
    assert (text, seen) == (None, [])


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


async def test_a_pdf_without_a_reader_and_a_page_with_no_text_give_none():
    def pdf(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})

    def bare(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<nav>Home</nav>", headers=HTML)

    assert (await fetch(pdf))[0] is None
    assert (await fetch(bare))[0] is None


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


async def test_an_http_address_a_source_gave_is_asked_over_https():
    text, seen = await fetch(page, url="http://europepmc.org/a")
    assert seen == ["europepmc.org"] and text is not None


def _dns(table: dict[str, list[str]]):
    async def resolve(host: str) -> list[str]:
        return table[host]

    return resolve


async def test_without_an_allowlist_any_public_repository_is_read():
    resolve = _dns({"repository.example.edu": ["93.184.216.34"]})
    text, seen = await fetch(
        page, url="https://repository.example.edu/paper", allowed=None, resolve=resolve
    )
    assert seen == ["repository.example.edu"] and text is not None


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


async def test_a_long_paper_is_kept_whole_and_read_where_it_speaks_of_a_word():
    from logos_question.literature.fulltext import places

    late = "One-hot\nencoder lagged by 1.59% in logistic regression."

    async def reader(data: bytes) -> str:
        return "Methods\n" + "word " * 20_000 + "\nReferences\nSmith.\nAppendix\n" + late

    def pdf(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})

    text, _ = await fetch(pdf, url="https://arxiv.org/pdf/2401.00001", pdf_text=reader)
    assert text.endswith(late)
    (spot,) = places(text, "one-hot encoder")
    assert "1.59%" in spot["text"] and late in text[spot["start"] :]
    assert places(text, "absent") == places(text, " ") == []


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (httpx.Response(403), "HTTP 403"),
        (httpx.Response(200, content=b"x", headers={"content-type": "image/png"}), "image/png"),
        (httpx.Response(200, text="<nav>Home</nav>", headers=HTML), "no text"),
        (httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}),
         "cannot be opened"),
    ],
)  # fmt: skip
async def test_an_address_that_gives_no_text_says_its_own_reason(answer, why):
    async def broken(data: bytes) -> str:
        raise RuntimeError("not a PDF")

    with pytest.raises(Unread, match=why):
        await fetch_sections(
            "https://arxiv.org/x", allowed_hosts=ALLOWED, pdf_text=broken,
            transport=httpx.MockTransport(lambda request: answer),
        )  # fmt: skip


async def test_a_page_that_opens_first_does_not_hide_the_paper_at_another_address():
    pages = {
        "https://a.org/x": "<h1>Checking your browser</h1><p>Enable cookies</p>",
        "https://b.org/y": "<h2>Results</h2><p>" + "The effect vanished once season was held. " * 9,
    }

    async def one(url: str) -> str:
        return await fetch_sections(url, allowed_hosts=["a.org", "b.org"], resolve=_no_dns,
            transport=httpx.MockTransport(lambda r: httpx.Response(
                200, text=pages[str(r.url)], headers=HTML)))  # fmt: skip

    (paper, check) = await read_open(list(pages), one)
    assert paper[0] == "https://b.org/y" and "season was held" in paper[1]
    assert check[0] == "https://a.org/x" and "Enable cookies" in check[1]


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
