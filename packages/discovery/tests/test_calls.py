"""The two model calls of the search are declared calls with hard rules, and the requests it makes
in parallel each end in a span."""

import pytest
from logos_contract.artifacts.discovery import SearchBrief
from logos_engine import MemoryLogStore, StandaloneHost, TokenBudget, Trace, UsageMeter
from logos_engine.harness.rules import violations
from logos_engine.harness.timing import summarize
from logos_engine.provider import ProviderUnavailable

from logos_discovery.pipeline import DiscoveryError, discover
from logos_discovery.prompts import (
    SCREEN_CALL,
    ScreenAnswer,
    brief_call,
    check_screen,
)
from tests.support import BRIEF, FakeSource, ScriptedModel, columns, hit

LIMITS = {"per_source": 10, "max_shown": 10, "max_bytes": 5000}
PROBLEM = {"text": "Does income affect health?"}


def host_of(model, events):
    budget = TokenBudget(10**9, name="stage")
    return StandaloneHost(
        model,
        budget=budget,
        usage=UsageMeter(budget=budget),
        engine_key="dataset",
        logs=MemoryLogStore(),
        emit=lambda kind, payload, summary=None: events.append(
            {"type": kind, "payload": payload, "ts": len(events)}
        ),
    )


def find(model, *sources, events=None, **overrides):
    import httpx

    offline = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    return discover(
        host_of(model, [] if events is None else events),
        PROBLEM,
        sources=list(sources),
        client=offline,
        **{**LIMITS, "widen": False, **overrides},
    )


def spans_of(events, **match):
    """The payloads of the span events whose fields equal ``match``."""
    found = [e["payload"] for e in events if e["type"] == "dataset.span"]
    return [s for s in found if all(s[key] == value for key, value in match.items())]


def manual(title, url):
    """A hit that needs no request to read, so no step of the search falls back."""
    return hit(title, access="manual", files=(), source_url=url)


def test_the_brief_and_the_screen_are_declared_calls_that_report_how_they_ended():
    events = []
    find(
        ScriptedModel(), FakeSource("fake", {"*": [manual("Wages", "https://a/1")]}), events=events
    )
    declared = [e["payload"]["call"] for e in events if e["type"] == "dataset.agent.call"]
    assert declared == ["discover.brief", "discover.screen"]
    spans = [
        e["payload"]
        for e in events
        if e["type"] == "dataset.span" and e["payload"]["kind"] == "call"
    ]
    assert [(s["name"], s["result"]) for s in spans] == [
        ("discover.brief", "accepted"),
        ("discover.screen", "accepted"),
    ]


def test_the_brief_rules_check_the_answer_the_harness_gets_and_refuse_a_bad_one():
    brief = SearchBrief.model_validate(BRIEF)
    assert violations(brief_call(None).rules, brief) == []
    one = SearchBrief.model_validate(BRIEF | {"concepts": BRIEF["concepts"][:1]})
    assert [problem for _, problem in violations(brief_call(None).rules, one)] == [
        "give 2 to 6 concepts, not 1"
    ]
    long_query = SearchBrief.model_validate(
        BRIEF | {"queries": ["one two three four five six seven eight nine"]}
    )
    assert violations(brief_call(None).rules, long_query)
    renamed = brief_call(["income", "wealth"])
    assert violations(renamed.rules, brief)
    # S3: queries and synonyms go to public portals, so the private dataset's title stays out
    private = brief_call(None, "Northfield Clinic Panel")
    assert violations(private.rules, brief) == []  # positive control: the brief names no title
    named = SearchBrief.model_validate(BRIEF | {"queries": ["northfield clinic panel wages"]})
    assert violations(private.rules, named)
    synonym = BRIEF["concepts"][0] | {"synonyms": ["Northfield-Clinic-Panel"]}
    hidden = SearchBrief.model_validate(BRIEF | {"concepts": [synonym, *BRIEF["concepts"][1:]]})
    assert violations(private.rules, hidden)


def test_a_brief_that_breaks_a_rule_is_refused_and_the_search_stops():
    model = ScriptedModel(brief=BRIEF | {"concepts": BRIEF["concepts"][:1]})
    with pytest.raises(DiscoveryError):
        find(model, FakeSource("fake"))


def answer(hit_id="H1", **fields):
    return {
        "id": hit_id,
        "concept_columns": {"income": "INC", "health": None},
        "fit": "strong",
        "why": "It fits.",
        "limits": "",
    } | fields


def read(args):
    return ScreenAnswer(args, {"H1": columns("INC")}, ["income", "health"])


BROKEN = {
    "an id that was not sent": {"hits": [answer(), answer("H9")]},
    "an id answered twice": {"hits": [answer(), answer()]},
    "an id with no answer": {"hits": []},
    "a key that is no concept": {"hits": [answer(concept_columns={"wealth": None})]},
    "a fit that is none of the three": {"hits": [answer(fit="great")]},
    "an empty reason": {"hits": [answer(why=" ")]},
}


@pytest.mark.parametrize("name", BROKEN)
def test_each_screen_rule_finds_what_the_validator_rejects(name):
    args = BROKEN[name]
    found = violations(SCREEN_CALL.rules, read(args))
    assert found, name
    columns_of = {"H1": columns("INC")}
    output, problems = check_screen(
        args, Trace(), columns=columns_of, concepts=["income", "health"]
    )
    assert output is None and problems


def test_a_good_answer_breaks_no_screen_rule():
    assert violations(SCREEN_CALL.rules, read({"hits": [answer()]})) == []


def test_a_provider_outage_on_the_brief_reaches_the_runner():
    class Down(ScriptedModel):
        def complete(self, messages, tools, **kwargs):
            raise ProviderUnavailable("down")

    with pytest.raises(ProviderUnavailable):
        find(Down(), FakeSource("fake"))


def test_each_parallel_request_ends_in_one_span_and_the_timing_reader_counts_them():
    sources = [
        FakeSource("a", {"*": [manual("Wages", "https://a/1")]}),
        FakeSource("b", {"*": [manual("Other", "https://b/2")]}),
    ]
    events = []
    find(ScriptedModel(), *sources, events=events)
    spans = [
        e["payload"]
        for e in events
        if e["type"] == "dataset.span" and e["payload"]["kind"] == "fanout"
    ]
    names = sorted(s["name"] for s in spans)
    assert names == ["enrich[0]", "enrich[1]", "resolve[0]", "resolve[1]", "search[0]", "search[1]"]
    assert all(s["result"] == "accepted" and s["ms"] >= 0 for s in spans)
    assert summarize(events).by_kind["fanout"]["count"] == 6


def test_a_request_that_fails_is_a_span_that_says_so_and_still_a_gap():
    events = []
    result = find(ScriptedModel(), FakeSource("down", fails=True), events=events)
    spans = [
        e["payload"]
        for e in events
        if e["type"] == "dataset.span" and e["payload"]["name"] == "search[0]"
    ]
    assert [s["result"] for s in spans] == ["fallback"]
    assert "down: ConnectError" in result.gaps
