from __future__ import annotations

from typing import Any

import pytest
from logos_engine.harness import Actor, Workspace

from logos_hypothesis.evidence import cards
from logos_hypothesis.evidence.cards import (
    CardDraft,
    _build,
    _card_task,
    _each,
    _in_quote,
    _interval_and_sign_problems,
    _read_full_text,
    _reported_numbers,
    _sample_sizes,
    card_problems,
    cards_pending,
    check_cards,
    included_records,
    numbers_in,
    records_without_card,
)
from logos_hypothesis.evidence.models import Card, Concept, Effect, Peco, Protocol, Quoted, Record
from logos_hypothesis.settings import HypothesisSettings


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


PROTOCOL = Protocol(
    version=1,
    question="Does remote work relate to satisfaction?",
    peco=Peco(kind_of_person="developers", exposure="setting", comparator="office", outcome="mood"),
    exposures=[Concept(key="remote", label="Remote work", columns=["RemoteWork"])],
    outcomes=[Concept(key="satisfaction", label="Satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote satisfaction"],
    locked=True,
)
ABSTRACT = (
    "We surveyed 1,234 developers. Remote work was associated with higher satisfaction "
    "(correlation 0.42, 95% CI 0.10-0.70) in 2020, p=0.03."
)


def _effect(**over: Any) -> Effect:
    base: dict[str, Any] = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "measure": "correlation",
        "value": 0.42,
        "ci_low": 0.10,
        "ci_high": 0.70,
        "direction": "positive",
        "quote": "higher satisfaction (correlation 0.42, 95% CI 0.10-0.70)",
        "exposure_text": "Remote work",
        "outcome_text": "satisfaction",
        "kind": "association",
        "outcome_good": "up",
        "exposure_column": "RemoteWork",
    }
    return Effect(
        **{**base, **over},
    )


def _card(**over: Any) -> Card:
    base: dict[str, Any] = {
        "card_id": "c1",
        "record_id": "r1",
        "population": Quoted(value="developers", quote="1,234 developers"),
        "sample_size": Quoted(value="1,234", quote="1,234 developers"),
        "effects": [_effect()],
    }
    return Card(
        **{**base, **over},
    )


def _record(record_id: str = "r1", abstract: str = ABSTRACT) -> Record:
    return Record(
        record_id=record_id,
        title="Remote work and satisfaction",
        abstract=abstract,
        found_in_round=1,
    )


def test_number_helpers_normalise_unicode_and_exclude_sample_year_and_p_value_tokens():
    assert numbers_in("−0.3, .25 and 1,234") == [-0.3, 0.25, 1234.0]
    assert _in_quote(0.3, [0.3])
    assert _reported_numbers("In 2020, n=1,234, p=0.03, effect 0.42", [1234]) == [0.42]


def test_card_problem_checks_cover_meaning_quotes_units_kinds_and_columns():
    bad = _card(
        effects=[
            _effect(
                exposure="other",
                exposure_text="not in source",
                outcome_text="",
                unit="not in source",
                result_population="not in source",
                same_scale_as_table=True,
                value=None,
                kind=None,
                outcome_good=None,
                exposure_column="Unknown",
                quote="not in source",
            )
        ]
    )
    problems = card_problems(
        bad,
        ABSTRACT,
        {"remote"},
        {"satisfaction"},
        {"remote": ["RemoteWork"]},
    )
    assert any("not an exposure key" in p for p in problems)
    assert any("exposure_text" in p and "not in the abstract" in p for p in problems)
    assert any("same_scale_as_table" in p for p in problems)
    assert any("kind is empty" in p for p in problems)
    assert any("outcome_good is empty" in p for p in problems)
    assert any("exposure_column" in p for p in problems)


def test_card_problem_checks_reject_bad_intervals_and_direction_signs_but_accept_a_backed_card():
    assert (
        card_problems(_card(), ABSTRACT, {"remote"}, {"satisfaction"}, {"remote": ["RemoteWork"]})
        == []
    )
    outside = _card(
        effects=[
            _effect(
                value=0.9,
                ci_low=0.1,
                ci_high=0.7,
                quote="higher satisfaction (correlation 0.9, 95% CI 0.1-0.7)",
            )
        ]
    )
    assert any(
        "outside its interval" in p
        for p in card_problems(
            outside,
            (
                "Remote work was associated with higher satisfaction "
                "(correlation 0.9, 95% CI 0.1-0.7)."
            ),
            {"remote"},
            {"satisfaction"},
        )
    )
    negative = _card(effects=[_effect(value=-0.42, direction="positive")])
    assert any(
        "negative but the direction is positive" in p
        for p in card_problems(negative, ABSTRACT, {"remote"}, {"satisfaction"})
    )
    ratio = _card(
        effects=[
            _effect(
                measure="odds ratio",
                value=0.7,
                direction="positive",
                quote="higher satisfaction odds ratio 0.7 (95% CI 0.1-0.7)",
            )
        ]
    )
    assert any(
        "ratio below 1" in p
        for p in card_problems(
            ratio,
            (
                "We surveyed 1,234 developers. Remote work was associated with "
                "higher satisfaction odds ratio 0.7 (95% CI 0.1-0.7)"
            ),
            {"remote"},
            {"satisfaction"},
            {"remote": ["RemoteWork"]},
        )
    )
    assert _interval_and_sign_problems(_effect(ci_low=0.8, ci_high=0.9))


def test_sample_size_and_build_helpers_preserve_scope_and_task_fields():
    card = _card()
    assert _sample_sizes(card) == [1234.0, 1234.0]
    assert _reported_numbers("500 people, 0.5", [500]) == [0.5]
    record = _record()
    task = _card_task(
        record, PROTOCOL, "nonce", [{"column": "RemoteWork", "unit": "binary"}], "methods"
    )
    assert task["table_columns"][0]["unit"] == "binary"
    assert task["full_text_sections"] != "methods"
    draft = CardDraft(effects=[_effect()])
    built = _build("card-r1", "r1", draft, "methods")
    assert built.scope == "full_text" and built.card_id == "card-r1" and built.record_id == "r1"


class _Ctx:
    def __init__(self, **settings: Any):
        self.settings = HypothesisSettings(**settings)
        self.events: list[dict[str, Any]] = []

    def emit(self, _kind: str, payload: dict[str, Any], **_: Any) -> None:
        self.events.append(payload)


@pytest.mark.asyncio
async def test_full_text_reading_reports_disabled_missing_refused_invalid_and_fetched_urls(
    monkeypatch: pytest.MonkeyPatch,
):
    record = _record()
    assert await _read_full_text(_Ctx(read_full_text=False), record) == (None, "")
    assert await _read_full_text(_Ctx(read_full_text=True), record) == (
        None,
        "no_open_access_address",
    )
    refused = record.model_copy(update={"oa_url": "https://example.com/paper"})
    assert await _read_full_text(_Ctx(read_full_text=True), refused) == (None, "host_not_allowed")
    invalid = record.model_copy(update={"oa_url": "http://[::1"})
    assert await _read_full_text(_Ctx(read_full_text=True), invalid) == (
        None,
        "not_readable_or_failed",
    )

    async def fetch(*args: Any, **kwargs: Any) -> str:
        return "methods and results"

    monkeypatch.setattr(cards.fulltext, "fetch_sections", fetch)
    allowed = record.model_copy(update={"oa_url": "https://example.com/paper"})
    ctx = _Ctx(read_full_text=True, full_text_hosts=["example.com"])
    assert await _read_full_text(ctx, allowed) == ("methods and results", "")


@pytest.mark.asyncio
async def test_each_runs_calls_concurrently_and_keeps_results_before_a_failure():
    ctx = _Ctx(card_concurrency=2)

    async def call(record_id: str) -> str:
        if record_id == "r2":
            raise ValueError("broken")
        return record_id.upper()

    results, stop = await _each(ctx, "step", ["r1", "r2"], call)
    assert results == {"r1": "R1"}
    assert isinstance(stop, ValueError)
    assert [p["record_id"] for p in ctx.events] == ["r1"]


def test_card_status_helpers_and_check_cards_report_missing_excluded_and_empty_states():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    assert not cards_pending(ws)
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    assert cards_pending(ws)
    ws.put("records", [_record().model_dump(mode="json")], Actor.code)
    ws.put(
        "screening",
        [
            {
                "record_id": "r1",
                "include": True,
                "decisions": [
                    {"record_id": "r1", "screener": "first", "include": True, "score": 1.0}
                ],
            }
        ],
        Actor.agent,
    )
    assert included_records(ws) == {"r1"}
    assert records_without_card(ws) == ["r1"]
    missing = check_cards(ws)
    assert not missing.ok and missing.reason == "the review has not recorded its evidence cards yet"
    ws.put("cards", [], Actor.agent)
    empty = check_cards(ws)
    assert empty.ok
    ws.put("cards", [_card().model_dump(mode="json")], Actor.agent)
    ws.put(
        "screening",
        [
            {
                "record_id": "r1",
                "include": False,
                "reason": "wrong_design",
                "decisions": [
                    {
                        "record_id": "r1",
                        "screener": "first",
                        "include": False,
                        "score": 0.2,
                        "reason": "wrong_design",
                    }
                ],
            }
        ],
        Actor.agent,
    )
    excluded = check_cards(ws)
    assert not excluded.ok and "excluded" in excluded.reason
