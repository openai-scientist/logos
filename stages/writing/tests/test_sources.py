import httpx
from logos_contract import Reference

from logos_writing.sources import Source, assign_keys, once_each, resolve

from .support.data import PLANTED_DOI, FakeSources, case_dict


def _refs():
    return [Reference.model_validate(r) for r in case_dict()["references"]]


def test_every_real_reference_is_verified_and_the_planted_doi_is_quarantined(sources):
    found = assign_keys([resolve(r, sources) for r in _refs()])
    status = {s.citation.split(". ")[0]: s.status for s in found}
    assert sum(s.status == "verified" for s in found) == 21
    planted = next(s for s in found if s.status != "verified")
    assert planted.status == "quarantined" and PLANTED_DOI in planted.reason
    assert planted.key == "ref17"
    assert {s.via for s in found if s.status == "verified"} == {"crossref", "arxiv", "openalex"}
    assert status


def test_keys_are_family_and_year_and_never_repeat(sources):
    found = assign_keys([resolve(r, sources) for r in _refs()])
    keys = [s.key for s in found]
    assert len(set(keys)) == len(keys)
    assert "realinho2022" in keys and "kapoor2023" in keys and "kapoor2024" in keys


def test_a_failed_lookup_leaves_the_reference_unresolved_never_invented():
    s = resolve(_refs()[0], FakeSources(down=True))
    assert s.status == "unresolved" and not s.title and s.reason == "Crossref could not be reached"


def test_a_failed_lookup_says_in_words_what_happened_with_the_status_code_it_got():
    import httpx

    ref = Reference(citation="Berens et al. (2019). Early detection. doi:10.1000/busy", note="")

    def busy(url: str, params: dict[str, str]) -> httpx.Response:
        return httpx.Response(503, request=httpx.Request("GET", url))

    def slow(url: str, params: dict[str, str]) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=httpx.Request("GET", url))

    def garbled(url: str, params: dict[str, str]) -> httpx.Response:
        return httpx.Response(200, text="<html>", request=httpx.Request("GET", url))

    assert resolve(ref, busy).reason == "Crossref answered the lookup with an error, HTTP 503"
    assert resolve(ref, slow).reason == "Crossref did not answer the lookup in time"
    assert resolve(ref, garbled).reason == "the answer of the lookup service could not be read"


def test_an_arxiv_paper_is_found_at_datacite_and_at_arxiv_when_datacite_cannot_answer():
    ref = next(r for r in _refs() if "arXiv:1606.06364" in r.citation)
    fake = FakeSources()
    found = resolve(ref, fake)
    assert found.status == "verified" and found.doi == "10.48550/arxiv.1606.06364"
    assert found.venue == "arXiv" and found.arxiv == "1606.06364"
    assert not [u for u in fake.requests if "export.arxiv.org" in u]
    slow = FakeSources(datacite_down=True)
    found = resolve(ref, slow)
    assert found.status == "verified" and found.via == "arxiv" and not found.doi
    assert [u for u in slow.requests if "export.arxiv.org" in u]


def test_an_openalex_hit_counts_only_when_its_title_is_in_the_citation(sources):
    ref = Reference(citation="Someone (2001). A paper nobody listed. https://example.org/x.pdf")
    assert resolve(ref, sources).status == "quarantined"


def test_a_busy_service_is_asked_again_after_the_wait_it_names():
    import httpx

    from logos_writing.sources import http_fetch

    answers = [
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(503),
        httpx.Response(200, json={"ok": True}),
    ]
    client = httpx.Client(transport=httpx.MockTransport(lambda request: answers.pop(0)))
    waits: list[float] = []
    response = http_fetch(client, sleep=waits.append)("https://api.openalex.org/works", {})
    assert response.status_code == 200 and waits == [3.0, 2.0]


def test_a_service_still_busy_after_the_last_try_gives_its_busy_answer():
    import httpx

    from logos_writing.sources import RETRIES, http_fetch

    calls: list[str] = []

    def busy(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(429, headers={"Retry-After": "600"})

    waits: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(busy))
    response = http_fetch(client, sleep=waits.append)("https://api.openalex.org/works", {})
    assert response.status_code == 429 and len(calls) == RETRIES + 1
    assert waits and max(waits) <= 8.0


def test_a_title_openalex_cannot_look_up_is_searched_at_crossref():
    import httpx

    ref = Reference(citation="Kim, J. (2024). Early warning for first-year students. Report.")
    asked: list[str] = []

    def fetch(url: str, params: dict[str, str]) -> httpx.Response:
        asked.append(url)
        request = httpx.Request("GET", url)
        if url.startswith("https://api.openalex.org/"):
            return httpx.Response(429, request=request)
        item = {
            "title": ["Early warning for first-year students"],
            "author": [{"family": "Kim", "given": "J."}],
            "issued": {"date-parts": [[2024]]},
            "type": "report",
            "DOI": "10.1000/early",
        }
        return httpx.Response(200, json={"message": {"items": [item]}}, request=request)

    found = resolve(ref, fetch)
    assert found.status == "verified" and found.via == "crossref" and found.doi == "10.1000/early"
    assert asked[0].startswith("https://api.openalex.org/")
    assert "https://api.crossref.org/works" in asked


def test_a_title_openalex_cannot_look_up_and_crossref_lacks_stays_unresolved():
    import httpx

    ref = Reference(citation="Ke, G. (2017). LightGBM: A highly efficient gradient boosting tree.")

    def fetch(url: str, params: dict[str, str]) -> httpx.Response:
        request = httpx.Request("GET", url)
        if url.startswith("https://api.openalex.org/"):
            return httpx.Response(429, request=request)
        return httpx.Response(200, json={"message": {"items": []}}, request=request)

    found = resolve(ref, fetch)
    assert found.status == "unresolved"
    assert found.reason.startswith("OpenAlex answered the lookup with an error, HTTP 429")


def test_a_doi_keeps_its_brackets_and_angle_brackets_and_loses_trailing_punctuation():
    from logos_writing.sources import doi_of

    citation = "Brier (1950). Verification. doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2."
    assert doi_of(citation) == "10.1175/1520-0493(1950)078<0001:vofeit>2.0.co;2"
    assert doi_of("See it (doi:10.1000/xyz).") == "10.1000/xyz"


def test_the_title_is_read_from_an_author_year_citation():
    from logos_writing.sources import title_of

    citation = "Ke et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. https://papers.nips.cc/x"
    assert title_of(citation) == "LightGBM: A Highly Efficient Gradient Boosting Decision Tree"


def _fetch(routes: dict[str, dict]):
    import httpx

    def fetch(url: str, params: dict[str, str]) -> httpx.Response:
        request = httpx.Request("GET", url)
        for prefix, body in routes.items():
            if url.startswith(prefix):
                return httpx.Response(200, json=body, request=request)
        return httpx.Response(404, request=request)

    return fetch


def _work(title: str, **kw) -> dict:
    return {
        "message": {
            "title": [title],
            "author": [{"family": "Berens", "given": "J."}],
            "issued": {"date-parts": [[2019]]},
            "type": "journal-article",
            "container-title": ["Journal of Educational Data Mining"],
            **kw,
        }
    }


def test_a_retracted_work_is_quarantined():
    from logos_contract import Reference

    from logos_writing.sources import resolve

    cite = "Berens et al. (2019). Early detection. doi:10.1000/retracted"
    ref = Reference(citation=cite, note="")
    found = resolve(
        ref,
        _fetch(
            {
                "https://api.crossref.org/works/10.1000/retracted": _work(
                    "Early detection",
                    **{"updated-by": [{"type": "retraction", "DOI": "10.1000/notice"}]},
                )
            }
        ),
    )
    assert found.status == "quarantined" and "retraction" in found.reason


def test_a_preprint_is_replaced_by_its_published_version():
    from logos_contract import Reference

    from logos_writing.sources import resolve

    ref = Reference(citation="Berens et al. (2019). Early detection. doi:10.5281/zenodo.1", note="")
    preprint = _work(
        "Early detection",
        **{
            "relation": {"is-preprint-of": [{"id-type": "doi", "id": "10.1000/published"}]},
            "container-title": ["Zenodo"],
        },
    )
    found = resolve(
        ref,
        _fetch(
            {
                "https://api.crossref.org/works/10.5281/zenodo.1": preprint,
                "https://api.crossref.org/works/10.1000/published": _work("Early detection"),
            }
        ),
    )
    assert found.doi == "10.1000/published" and found.replaced_from == "10.5281/zenodo.1"
    assert found.venue == "Journal of Educational Data Mining"


def test_a_repository_given_as_venue_is_flagged_for_the_authors():
    from logos_contract import Reference

    from logos_writing.sources import resolve

    cite = "Dekker et al. (2009). Predicting dropout. doi:10.1000/portal"
    ref = Reference(citation=cite, note="")
    found = resolve(
        ref,
        _fetch(
            {
                "https://api.crossref.org/works/10.1000/portal": _work(
                    "Predicting dropout", **{"container-title": ["TU/e Research Portal"]}
                )
            }
        ),
    )
    assert found.status == "verified"
    assert any(f.startswith("venue_unverified") for f in found.flags)


def test_a_citation_with_no_title_is_never_taken_for_a_work_it_does_not_name():
    from logos_writing.sources import CROSSREF_SEARCH

    asked: list[str] = []

    def fetch(url: str, params: dict[str, str]) -> httpx.Response:
        asked.append(url)
        # Crossref offers a work whose title the citation does not hold.
        return httpx.Response(
            200,
            json={"message": {"items": [{"title": ["Predicting dropout"], "DOI": "10.1/x"}]}},
            request=httpx.Request("GET", url),
        )

    found = resolve(Reference(citation="https://openalex.org/W7198931132", note=""), fetch)
    # No title to put to OpenAlex: only the Crossref search by the citation is asked, and the
    # work it offers is not taken.
    assert asked == [CROSSREF_SEARCH]
    assert found.status != "verified" and not found.doi


def test_a_crossref_deposit_that_copies_one_whole_name_into_every_family_is_read_by_given():
    from logos_writing.sources import Source, _crossref_authors, short_authors

    broken = [
        {"given": "Jessica Quach", "family": "Jessica Quach"},
        {"given": "Reza Malekian", "family": "Jessica Quach"},
    ]
    assert _crossref_authors(broken) == ["Quach, Jessica", "Malekian, Reza"]
    # A family the publisher deposited as initials is kept as deposited.
    assert _crossref_authors(
        [{"given": "Sathishkumar", "family": "V E"}, {"given": "Yongyun", "family": "Cho"}]
    ) == [
        "V E, Sathishkumar",
        "Cho, Yongyun",
    ]
    source = Source(
        key="q",
        citation="",
        note="",
        status="verified",
        title="T",
        authors=_crossref_authors(broken),
    )
    assert short_authors(source) == "Quach and Malekian"


def test_a_work_crossref_holds_no_abstract_of_takes_it_from_openalex():
    from logos_contract import Reference

    from logos_writing.sources import resolve

    ref = Reference(citation="Berens et al. (2019). Early detection. doi:10.1000/plain", note="")
    routes = {"https://api.crossref.org/works/10.1000/plain": _work("Early detection")}
    alone = resolve(ref, _fetch(routes))
    assert alone.status == "verified" and alone.unreadable
    index = {"Weather": [0], "lowered": [1], "the": [2], "error.": [3]}
    routes["https://api.openalex.org/works/doi:10.1000/plain"] = {"abstract_inverted_index": index}
    found = resolve(ref, _fetch(routes))
    assert found.via == "crossref" and found.abstract == "Weather lowered the error."
    assert not found.unreadable


def test_a_lookup_a_busy_service_failed_is_asked_again_in_rounds_after_longer_pauses():
    from logos_writing.sources import BUSY_PAUSES, Source, looked_up_again

    refs = [Reference(citation=f"Ref {n}.") for n in range(3)]
    found = [
        Source(
            citation="Ref 0.",
            note="",
            status="unresolved",
            reason="OpenAlex answered the lookup with an error, HTTP 429",
        ),
        Source(citation="Ref 1.", note="", status="unresolved", reason="Crossref has no record"),
        Source(citation="Ref 2.", note="", status="verified", title="Two"),
    ]
    asked: list[str] = []
    waits: list[float] = []

    def look(ref: Reference) -> Source:
        asked.append(ref.citation)
        return Source(citation=ref.citation, note="", status="verified", title="Zero")

    out = looked_up_again(found, refs, look, waits.append)
    assert asked == ["Ref 0."] and waits == [BUSY_PAUSES[0]]
    assert [s.status for s in out] == ["verified", "unresolved", "verified"]
    # Nothing busy: nothing is asked again, and nobody waits.
    assert looked_up_again(out, refs, look, waits.append) == out and waits == [BUSY_PAUSES[0]]

    # A service down through the first rounds (v143: Crossref, 16 of 24 sources) is waited out.
    down = [
        Source(
            citation="Ref 0.", note="", status="unresolved", reason="Crossref could not be reached"
        )
    ]
    tries: list[float] = []

    def later(ref: Reference) -> Source:
        if len(tries) < len(BUSY_PAUSES):
            return down[0]
        return Source(citation=ref.citation, note="", status="verified", title="Back")

    out = looked_up_again(down, refs[:1], later, tries.append)
    assert tries == list(BUSY_PAUSES) and out[0].status == "verified"
    tries.clear()
    out = looked_up_again(down, refs[:1], lambda ref: down[0], tries.append)
    assert tries == list(BUSY_PAUSES) and out[0].status == "unresolved"


def test_sources_a_service_did_not_answer_are_the_researchers_to_settle():
    """v143: an outage at intake left 16 of 24 sources unchecked and the paper went on with two
    prior studies. Now the researcher is asked; the paper goes on without them only when told."""
    from logos_writing.sources import Source
    from logos_writing.steps.intake import LOOKUP_ASKS, lookups_settled

    refs = [Reference(citation=f"Ref {n}.") for n in range(2)]
    down = Source(
        citation="Ref 0.", note="", status="unresolved", reason="Crossref could not be reached"
    )
    found = [down, Source(citation="Ref 1.", note="", status="verified", title="One")]

    class Ctx:
        def __init__(self, answers):
            self.answers, self.asked = list(answers), []

        def ask(self, question, options, recommended, why, **kw):
            self.asked.append((question, [o.id for o in options], recommended, kw.get("held")))
            return type("A", (), {"option_id": self.answers.pop(0)})()

    back = Source(citation="Ref 0.", note="", status="verified", title="Zero")
    ctx = Ctx(["again"])
    out = lookups_settled(ctx, found, refs, lambda ref: back, lambda s: None)
    assert out[0].status == "verified" and len(ctx.asked) == 1
    question, options, recommended, held = ctx.asked[0]
    assert "1 of the 2 sources" in question and "Crossref could not be reached" in question
    assert options == ["again", "without"] and recommended == "again" and held == ["1", "2"]

    ctx = Ctx(["without"])
    out = lookups_settled(ctx, found, refs, lambda ref: down, lambda s: None)
    assert out[0].status == "unresolved" and len(ctx.asked) == 1

    # Asked again every time and the service never answers: the asks stop.
    ctx = Ctx(["again"] * LOOKUP_ASKS)
    out = lookups_settled(ctx, found, refs, lambda ref: down, lambda s: None)
    assert out[0].status == "unresolved" and len(ctx.asked) == LOOKUP_ASKS


def test_an_author_deposited_in_capitals_is_cited_as_a_name():
    from logos_writing.sources import _crossref_authors

    old = [{"family": "PRENTICE", "given": "R. L."}, {"family": "van der Berg", "given": "Ann"}]
    assert _crossref_authors(old) == ["Prentice, R. L.", "van der Berg, Ann"]


def test_a_surname_s_particle_left_in_the_given_name_goes_back_to_the_surname():
    """IEEE deposits "Andrea Dal" "Pozzolo": the paper cited "Pozzolo et al. (2015)"."""
    from logos_writing.sources import _crossref_authors

    kept = [
        {"family": "Pozzolo", "given": "Andrea Dal"},
        {"family": "Broucke", "given": "Seppe Vanden"},
        {"family": "Berg", "given": "Ann van der"},
        {"family": "Nguyen", "given": "Thi Van"},
        {"family": "Zhang", "given": "Yu Di"},
    ]
    assert _crossref_authors(kept) == [
        "Dal Pozzolo, Andrea",
        "Vanden Broucke, Seppe",
        "van der Berg, Ann",
        "Nguyen, Thi Van",
        "Zhang, Yu Di",
    ]


def test_a_work_found_twice_is_listed_once_and_keeps_its_card():
    """The lookup of a card failed at first and was answered later, after the reference it shares
    its paper with was taken: the paper cited the work and listed it as one it does not cite."""

    def work(doi, card="", status="verified"):
        return Source(citation=doi, note="", doi=doi, card_id=card, status=status, year=2024)

    found = once_each(
        [
            work("10.1/a"),
            work("10.1/b", "card-1"),
            work("10.1/A", "card-2"),
            work("10.1/b", "card-3"),
            work("10.1/c", status="unresolved"),
            work("10.1/c", status="unresolved"),
        ]
    )
    assert [(s.doi, s.card_id) for s in found] == [
        ("10.1/a", "card-2"),
        ("10.1/b", "card-1"),
        ("10.1/c", ""),
        ("10.1/c", ""),
    ]
