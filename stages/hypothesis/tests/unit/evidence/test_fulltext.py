"""The full-text fetch: no request reaches a host the guards refuse (redirect hops included), and
an allowed host gives the methods and results a card is then read from and its quotes checked
against."""

from types import SimpleNamespace

import httpx
import pytest

from logos_hypothesis.evidence.cards import CardDraft, _build, _read_full_text, card_problems
from logos_hypothesis.evidence.findings import source_of
from logos_hypothesis.evidence.fulltext import fetch_sections
from logos_hypothesis.evidence.models import Card, Effect, Quoted, Record
from logos_hypothesis.settings import HypothesisSettings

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

    text = await fetch_sections(
        url,
        allowed_hosts=kw.pop("allowed", ALLOWED),
        max_bytes=kw.pop("max_bytes", 1_000_000),
        timeout_sec=5,
        max_chars=kw.pop("max_chars", 30_000),
        transport=httpx.MockTransport(spy),
    )
    return text, seen


def page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=PAGE, headers=HTML)


@pytest.mark.parametrize(
    ("oa_url", "reason"),
    [
        ("", "no_open_access_address"),
        ("https://example.org/paper.pdf", "host_not_allowed"),
    ],
)
async def test_a_card_read_from_its_abstract_says_why_no_full_text_was_read(oa_url, reason):
    ctx = SimpleNamespace(settings=HypothesisSettings())
    record = Record(record_id="r1", title="A study", found_in_round=1, oa_url=oa_url)
    assert await _read_full_text(ctx, record) == (None, reason)
    off = SimpleNamespace(settings=HypothesisSettings(read_full_text=False))
    assert await _read_full_text(off, record) == (None, "")  # control: reading is off, no reason


async def test_an_allowed_host_gives_the_methods_and_results_only():
    text, seen = await fetch(page)
    assert seen == ["europepmc.org"]
    assert text is not None
    assert "412 students" in text and "r = 0.31" in text
    assert "Remote work is common" not in text and "Limits are many" not in text
    assert "secret" not in text and "Login" not in text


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
        "https://localhost/admin",
        "https://[::1]/",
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
    ["https://evil.example.com/a", "http://europepmc.org/a", "https://127.0.0.1/a"],
)
async def test_a_first_request_off_the_allowlist_is_refused(url: str):
    text, seen = await fetch(page, url=url)
    assert (text, seen) == (None, [])


async def test_a_response_over_the_size_cap_is_dropped_not_truncated():
    text, _ = await fetch(page, max_bytes=100)
    assert text is None


async def test_a_pdf_or_a_text_without_methods_or_results_is_no_full_text():
    def pdf(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})

    def bare(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<p>Just an abstract.</p>", headers=HTML)

    assert (await fetch(pdf))[0] is None
    assert (await fetch(bare))[0] is None


async def test_a_card_read_from_full_text_has_its_quotes_checked_against_that_text():
    sections = await fetch(page)
    assert sections[0] is not None
    record = Record(
        record_id="r1", title="A study", abstract="We studied students.", found_in_round=1
    )
    quote = "Study time was associated with higher grades (r = 0.31)"
    effect = Effect(
        exposure="study",
        outcome="grades",
        measure="correlation",
        value=0.31,
        direction="positive",
        quote=quote,
        exposure_text="Study time",
        outcome_text="grades",
        kind="association",
        outcome_good="up",
    )
    draft = CardDraft(
        effects=[effect], population=Quoted(value="students", quote="We studied students")
    )
    full: Card = _build("card-r1", "r1", draft, sections[0])
    abstract_only: Card = _build("card-r1", "r1", draft, None)
    assert (full.scope, abstract_only.scope) == ("full_text", "abstract")
    texts = {"r1": sections[0]}
    exposures, outcomes = {"study"}, {"grades"}
    assert card_problems(full, source_of(full, record, texts), exposures, outcomes) == []
    # the control: the same quote is not in the abstract, so an abstract-only card is refused
    source = source_of(abstract_only, record, texts)
    assert card_problems(abstract_only, source, exposures, outcomes)
