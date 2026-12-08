"""Structured cards: one model call per included record fills a card from the abstract, and from
the methods and results of its open-access full text when one could be read. Code sets the ids and
the scope and proves every quote and every number against that source text."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import Any, Literal

import httpx
from logos_engine import Finish, run_call
from logos_engine.harness import (
    Actor,
    CheckResult,
    Workspace,
    current_workspace,
)
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from logos_engine.quotes import normalise_quote
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis import live_events
from logos_hypothesis.evidence.reading import reading_options
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.names import ENGINE_KEY

from . import concept, construct, fulltext
from .findings import source_of
from .models import (
    Card,
    ConceptMatch,
    Effect,
    Protocol,
    Quoted,
    QuoteSupport,
    Record,
    Screening,
    kept_for,
)
from .support import check_card, store_support

#: The activity event of the extraction's progress: one each time the calls of a card end.
CARD_PROGRESS = f"{ENGINE_KEY}.cards_progress"
add_sentences(
    {
        "en": {CARD_PROGRESS: "Reading each paper closely: {done} of {total} done."},
        "vi": {CARD_PROGRESS: "Đang đọc kỹ từng bài: xong {done}/{total} bài."},
    }
)

#: The Quoted fields of a card, in the order the problems are listed.
_QUOTED_FIELDS = ("population", "setting", "design", "sample_size", "theory")
_SHOWN_PROBLEMS = 6
_TOLERANCE = 1e-9

_NUMBER = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)",
)

SYSTEM = f"""\
You fill one evidence card from the title and abstract of one study. Use only the abstract; never
add what it does not say. Answer by calling finish. When the task has full_text_sections, they are
the methods and results of the paper; a quote may come from the abstract or from those sections.

Rules, all checked by code:
- population, setting, design and sample_size each have a value and a quote. Give both, or leave
  both empty (null) when the abstract does not report it.
- theory is the theory, model or mechanism the study says its question or its result rests on (a
  named theory, or the process it names as the reason for the result), with its quote. Leave both
  empty when the abstract names none; a result is never a theory.
- Each number in such a value is in its quote, written as the quote writes it: "Sixty nurses"
  stays in words, and two numbers of the quote are not added up into one.
- A quote is copied from the abstract word for word. Do not paraphrase, join two passages or
  change a number.
- effects lists each reported result of an exposure on an outcome. exposure is a key of a concept
  of kind "exposure" and outcome a key of a concept of kind "outcome" in the task; use no other
  key. Use the task's constructs, including a neighbouring measure or intervention when the study
  supports a bridge to that pair. Record the study's own measures and quote so the concept check
  can judge the bridge. An exact match to a table column is unnecessary for a concept effect.
- Each effect has a measure (for example "odds ratio", "mean difference", "correlation"), a
  direction, and a quote copied from the abstract.
- direction says what happens to the outcome as the study measured it when the exposure rises or
  is present: positive (it goes up), negative (it goes down), null (no change) or mixed. Say what
  the numbers say, whether that is good or bad.
- exposure_text and outcome_text are the study's own words for the exposure and the outcome of
  this result, copied from the abstract word for word. Each effect has both.
- Each effect has a kind: contrast (groups or conditions compared), association (a relation along
  a measure) or descriptive (a level in one group, with no relation).
- Each effect has an outcome_good: up when a rise of outcome_text is good for those studied (for
  example recovery), down when a fall is good (for example mortality), neither when it is neither.
- exposure_column is the one column listed under the exposure concept in the task that measures
  exposure_text. Give null when no listed column does; never give a column that is not listed.
- unit is the unit or scale of value as the abstract words it ("mm Hg", "per standard
  deviation", "odds ratio"), copied word for word; null when the abstract states none.
  result_population is the group this result is about when it is only a part of the study's
  population ("girls", "adults over 60"), copied word for word; null when it is the whole study.
- same_scale_as_table is true when value is in the unit of the table's column of this exposure and
  the column of this outcome (the task lists their units), false when it is on another scale (a
  percentage, a standardised or per-year change, a ratio, another unit), and null when there is no
  value or the units give no ground. Never convert a value.
- direction is read for the exposure as it rises or is present, never for its fall. When the
  abstract words the exposure as a fall ("a decline of 1 session was associated with higher SBP"),
  give the opposite direction ("negative": the outcome falls when the exposure rises).
- exposure_low_end is true when exposure_text names the low end, the absence or the failure of
  the task's exposure concept ("low grades" or "failing a course" for a concept of grades, "no
  exercise" for one of exercise), so the concept rises as exposure_text falls. direction stays
  the one of exposure_text as the abstract words it; code turns it over for the concept. Leave it
  false when exposure_text is the concept itself or its high end.
- value, ci_low and ci_high are numbers that appear in that effect's quote. If the quote says
  "decreased by 0.3", the value may be -0.3. Leave a number null when the abstract does not give it.
- value is the effect itself, never a sample size, a year or a p-value. ci_low is not above
  ci_high, and value lies between them. For a difference, correlation or coefficient the sign of
  value matches the direction and the words of the quote. For a ratio, a value above 1 is positive
  and a value below 1 is negative.
- An abstract with no effect gives an empty effects list.
- When the task has kept_for, it says why the study is in the review: the cells it bears on, or a
  purpose (a mechanism, a rival explanation, a method). Use those cells as leads and look for
  reported results on any pair in the task, even if screening kept the paper for another purpose.
  Record a mechanism the study names in theory. A theory alone supplies no effect.

{RULE} A quote never contains a marker."""


class CardDraft(BaseModel):
    """What the model fills; code adds the card id, the record id and the scope."""

    model_config = ConfigDict(extra="forbid")

    population: Quoted = Field(default_factory=Quoted)
    setting: Quoted = Field(default_factory=Quoted)
    design: Quoted = Field(default_factory=Quoted)
    sample_size: Quoted = Field(default_factory=Quoted)
    theory: Quoted = Field(default_factory=Quoted)
    effects: list[Effect] = Field(default_factory=list)


class DeepRead(BaseModel):
    """Why one record is worth extracting, in the agent's words."""

    record_id: str
    kind: Literal["cell", "mechanism", "rival", "method", "hypothesis"] = Field(
        description="What the reading is for: a cell of the question, a mechanism, a rival "
        "explanation, a method the analysis needs, or a new hypothesis.",
    )
    reason: str = Field(min_length=1, pattern=r"\S", description="Why this reading matters.")


class ExtractArgs(BaseModel):
    record_ids: list[str] = Field(
        default_factory=list,
        description="The selected records to extract. Empty only settles the stored cards.",
    )
    extract: list[DeepRead] = Field(default_factory=list)
    deep: list[DeepRead] = Field(
        default_factory=list,
        description="Records to read deeply, each with the reason. A record not named here is "
        "read from its title and abstract, and the review states how many were. Name a record "
        "when its methods and results can matter: a number for a cell, a mechanism, a rival "
        "explanation, a method, a new hypothesis. Whether it has a cell does not decide it.",
    )


def numbers_in(text: str) -> list[float]:
    """The numeric tokens of a quote: "0.25", ".25", "-0.3", "−0.3", "1,234", "25%" (as 25)."""
    folded = unicodedata.normalize("NFKC", text).replace("−", "-")
    return [float(token.replace(",", "")) for token in _NUMBER.findall(folded)]


def _in_quote(value: float, tokens: list[float]) -> bool:
    """A value matches a token, or its absolute value does: a quote may say "decreased by 0.3"
    for -0.3 (and the reverse)."""
    return any(abs(abs(value) - abs(token)) < _TOLERANCE for token in tokens)


def _found(quote: str, source: str) -> bool:
    norm = normalise_quote(quote)
    return bool(norm) and norm in source


def _meaning_problems(effect: Effect, source: str, columns: Collection[str] | None) -> list[str]:
    """Why an effect does not say what it is about: words that are not in the abstract, a kind or
    a good side it left out, or a column its exposure concept does not list."""
    problems: list[str] = []
    for label, text in (
        ("exposure_text", effect.exposure_text),
        ("outcome_text", effect.outcome_text),
    ):
        if not text.strip():
            problems.append(f"{label} is empty; copy the study's words for it from the abstract")
        elif not _found(text, source):
            problems.append(f"{label} {text[:80]!r} is not in the abstract word for word")
    for label, text in (("unit", effect.unit), ("result_population", effect.result_population)):
        if text is not None and not _found(text, source):
            problems.append(f"{label} {text[:80]!r} is not in the abstract word for word")
    if effect.same_scale_as_table is not None and effect.value is None:
        problems.append("same_scale_as_table is set but the effect has no value; leave it null")
    if effect.kind is None:
        problems.append("kind is empty; use contrast, association or descriptive")
    if effect.outcome_good is None:
        problems.append("outcome_good is empty; use up, down or neither")
    listed = sorted(columns or ())
    if effect.exposure_column is not None and effect.exposure_column not in listed:
        problems.append(
            f"exposure_column {effect.exposure_column!r} is not a column of this exposure; use "
            f"one of {listed} or null"
        )
    return problems


def card_problems(
    card: Card,
    abstract: str,
    exposures: set[str],
    outcomes: set[str],
    columns: Mapping[str, Collection[str]] | None = None,
) -> list[str]:
    """Why a card is not backed by its abstract or names a concept in the wrong role (empty when
    it is neither). ``columns`` holds the columns each exposure concept lists."""
    source = normalise_quote(abstract)
    problems: list[str] = []
    for name in _QUOTED_FIELDS:
        quoted: Quoted = getattr(card, name)
        value = (quoted.value or "").strip()
        quote = (quoted.quote or "").strip()
        if value and not quote:
            problems.append(f"{name} has a value but no quote from the abstract")
        elif quote and not value:
            problems.append(f"{name} has a quote but no value; fill both or leave both empty")
        elif quote and not _found(quote, source):
            problems.append(f"{name} quote {quote[:80]!r} is not in the abstract word for word")
        elif quote:
            tokens = numbers_in(quote)
            problems += [
                f"{name} value number {number:g} is not in its quote; write it as the quote does"
                for number in numbers_in(value)
                if not _in_quote(number, tokens)
            ]
    for i, effect in enumerate(card.effects, start=1):
        for role, key, allowed in (
            ("exposure", effect.exposure, exposures),
            ("outcome", effect.outcome, outcomes),
        ):
            if key not in allowed:
                problems.append(
                    f"effect {i}: {role} {key!r} is not an {role} key; use one of {sorted(allowed)}"
                )
        problems += [
            f"effect {i}: {p}"
            for p in _meaning_problems(effect, source, (columns or {}).get(effect.exposure))
        ]
        if not _found(effect.quote, source):
            problems.append(
                f"effect {i}: quote {effect.quote[:80]!r} is not in the abstract word for word"
            )
            continue
        before = len(problems)
        tokens = numbers_in(effect.quote)
        reported = _reported_numbers(effect.quote, _sample_sizes(card))
        for label, number in (
            ("value", effect.value),
            ("ci_low", effect.ci_low),
            ("ci_high", effect.ci_high),
        ):
            if number is None:
                continue
            if not _in_quote(number, tokens):
                problems.append(f"effect {i}: {label} {number:g} is not in its quote")
            elif not _in_quote(number, reported):
                problems.append(
                    f"effect {i}: {label} {number:g} is a sample size, a year or a p-value of "
                    "its quote, not the effect"
                )
        if len(problems) == before:
            problems += [f"effect {i}: {p}" for p in _interval_and_sign_problems(effect)]
    return problems


#: Words that follow a sample size in an abstract ("500 adults").
_SUBJECTS = (
    r"participants?|adults?|patients?|students?|respondents?|people|persons?|children|women|men|"
    r"subjects?|employees?|workers?|individuals?|households?|schools?|cases?|observations?|"
    r"studies|trials|developers?|users?"
)
_AFTER_SIZE = re.compile(rf"\s*(?:[\w-]+\s+){{0,2}}(?:{_SUBJECTS})\b", re.I)
_BEFORE_SIZE = re.compile(r"\bn\s*=\s*$", re.I)
_BEFORE_P = re.compile(r"\bp(?:\s*-?\s*value)?\s*(?:=|<|>|≤|≥|<=|>=)\s*$", re.I)
_YEARS = range(1900, 2101)
#: Measures whose sign is the direction of the effect.
_SIGNED = ("difference", "correlation", "coefficient", "beta", "slope", "cohen", "hedges", "smd")
_DOWN = re.compile(r"\b(?:decreas\w*|lower\w*|reduc\w*|fell|declin\w*|drop\w*)\b", re.I)
_UP = re.compile(r"\b(?:increas\w*|higher|rais\w*|rose|grew|gain\w*|improv\w*)\b", re.I)


def _sample_sizes(card: Card) -> list[float]:
    """The numbers of the card's sample size field."""
    return numbers_in(f"{card.sample_size.value or ''} {card.sample_size.quote or ''}")


def _reported_numbers(quote: str, sample_sizes: list[float]) -> list[float]:
    """The numbers of a quote that can be the effect: not the sample size, not a year when the
    quote holds another number, not a p-value."""
    folded = unicodedata.normalize("NFKC", quote).replace("−", "-")
    found = list(_NUMBER.finditer(folded))
    kept: list[float] = []
    for match in found:
        text = match.group().replace(",", "")
        number = float(text)
        before, after = folded[: match.start()], folded[match.end() :]
        is_year = len(found) > 1 and text.isdigit() and int(text) in _YEARS and len(text) == 4
        if (
            is_year
            or _BEFORE_P.search(before)
            or _BEFORE_SIZE.search(before)
            or (number.is_integer() and _AFTER_SIZE.match(after))
            or (number.is_integer() and any(abs(number - s) < _TOLERANCE for s in sample_sizes))
        ):
            continue
        kept.append(number)
    return kept


def _interval_and_sign_problems(effect: Effect) -> list[str]:
    problems: list[str] = []
    low, high, value = effect.ci_low, effect.ci_high, effect.value
    if low is not None and high is not None and low > high:
        problems.append(f"ci_low {low:g} is above ci_high {high:g}")
    if value is not None:
        for label, bound, outside in (
            ("ci_low", low, low is not None and value < low),
            ("ci_high", high, high is not None and value > high),
        ):
            if outside:
                problems.append(f"value {value:g} lies outside its interval ({label} {bound:g})")
        if any(word in effect.measure.lower() for word in _SIGNED):
            if value > 0 and effect.direction == "negative":
                problems.append(f"value {value:g} is positive but the direction is negative")
            elif value < 0 and effect.direction == "positive":
                problems.append(f"value {value:g} is negative but the direction is positive")
            elif value > 0 and _DOWN.search(effect.quote) and not _UP.search(effect.quote):
                problems.append(
                    f"value {value:g} is positive but the quote says the outcome went down; "
                    "give a negative value"
                )
        elif "ratio" in effect.measure.lower():
            if value > 1 and effect.direction == "negative":
                problems.append(f"value {value:g} is a ratio above 1 but the direction is negative")
            elif value < 1 and effect.direction == "positive":
                problems.append(f"value {value:g} is a ratio below 1 but the direction is positive")
    return problems


def _concepts(protocol: Protocol) -> tuple[set[str], set[str]]:
    return {c.key for c in protocol.exposures}, {c.key for c in protocol.outcomes}


def _exposure_columns(protocol: Protocol) -> dict[str, list[str]]:
    return {c.key: c.columns for c in protocol.exposures}


def _included_ids(ws: Workspace) -> list[str]:
    return [
        s.record_id
        for s in (Screening.model_validate(x) for x in ws.get("screening") or [])
        if s.include
    ]


def _column_units(ws: Workspace, protocol: Protocol) -> list[dict[str, str]]:
    """The unit of each table column that measures a concept of the protocol, from the dictionary;
    empty without a snapshot. The units let the extraction judge whether a quoted value is on the
    table's scale."""
    wanted = [
        column
        for group in (protocol.exposures, protocol.outcomes)
        for concept in group
        for column in concept.columns
    ]
    rows = {r["column"]: r for r in (ws.get("snapshot") or {}).get("dictionary") or []}
    return [
        {"column": column, "unit": str(rows[column].get("unit") or "")}
        for column in dict.fromkeys(wanted)
        if column in rows
    ]


def _card_task(
    record: Record,
    protocol: Protocol,
    nonce: str,
    units: list[dict[str, str]] | None = None,
    sections: str | None = None,
    kept: tuple[list[str], str] | None = None,
) -> dict[str, Any]:
    cells, purpose = kept or ([], "")
    return {
        **({"table_columns": units} if units else {}),
        **(
            {"kept_for": {"cells": cells, **({"purpose": purpose} if purpose else {})}}
            if cells or purpose
            else {}
        ),
        "title": frame(record.title, nonce),
        "abstract": frame(record.abstract, nonce),
        **({"full_text_sections": frame(sections, nonce)} if sections else {}),
        "review_population": protocol.peco.population,
        "constructs": construct.definition(protocol),
        "concepts": [
            {
                "key": c.key,
                "label": c.label,
                "kind": kind,
                **({"columns": c.columns} if kind == "exposure" else {}),
            }
            for kind, group in (("exposure", protocol.exposures), ("outcome", protocol.outcomes))
            for c in group
        ],
    }


def _build(
    card_id: str,
    record_id: str,
    draft: CardDraft,
    sections: str | None,
    deep_reason: str = "",
    extraction_reason: str = "",
) -> Card:
    scope = "full_text" if sections else "abstract"
    return Card(
        card_id=card_id,
        record_id=record_id,
        scope=scope,
        deep_reason=deep_reason,
        extraction_reason=extraction_reason,
        **dict(draft),
    )


#: The reasons a card was read from the abstract although full text reading is on.
NO_OA_URL = "no_open_access_address"
HOST_NOT_ALLOWED = "host_not_allowed"
NOT_READ = "not_readable_or_failed"
#: The agent named no reason to read the record deeply, so its card comes from the abstract.
NO_DEEP = "no_deep_reading_stated"


async def _read_full_text(ctx: Any, record: Record) -> tuple[str | None, str]:
    """The methods and results of the record's open-access copy and an empty reason, or None and
    the reason the card is read from the abstract (empty when reading full text is off)."""
    cfg = ctx.settings
    if not cfg.read_full_text:
        return None, ""
    if not record.oa_url:
        return None, NO_OA_URL
    try:
        fulltext.check_request(httpx.URL(record.oa_url), cfg.full_text_hosts)
    except fulltext.Refused:
        return None, HOST_NOT_ALLOWED
    except httpx.InvalidURL:
        return None, NOT_READ
    found = await fulltext.fetch_sections(
        record.oa_url,
        allowed_hosts=cfg.full_text_hosts,
        max_bytes=cfg.full_text_max_bytes,
        timeout_sec=cfg.full_text_timeout_sec,
        max_chars=cfg.full_text_max_chars,
    )
    return (found, "") if found else (None, NOT_READ)


async def _extract(ctx: Any, args: ExtractArgs) -> dict[str, Any]:
    ws = current_workspace()
    raw = ws.get("protocol")
    if raw is None:
        return {"error": "there is no protocol yet; write and lock it first"}
    protocol = Protocol.model_validate(raw)
    records = {r.record_id: r for r in (Record.model_validate(x) for x in ws.get("records") or [])}
    included = _included_ids(ws)
    included_set = set(included)
    cards = [Card.model_validate(x) for x in ws.get("cards") or []]
    if args.record_ids:
        outside = [r for r in args.record_ids if r not in included]
        if outside:
            return {"error": f"these records are not finally included: {outside}"}
        wanted = list(dict.fromkeys(args.record_ids))
    else:
        wanted = []
    exposures, outcomes = _concepts(protocol)
    columns = _exposure_columns(protocol)
    kept_by_record = {s["record_id"]: kept_for(s) for s in ws.get("screening") or []}
    deep = {d.record_id: d for d in args.deep if d.record_id in included_set}
    purposes = {d.record_id: d for d in args.extract} | deep
    read: dict[str, str] = {}  # the full-text sections of the records whose card used them
    unread: dict[str, str] = {}  # why the card of a record was read from its abstract

    async def fill(record_id: str) -> Card | str:
        """The card of the record, or the reason it has none."""
        record = records.get(record_id)
        if record is None:
            return "the record is not stored"
        card_id = f"card-{record_id}"
        cells, _ = kept_by_record.get(record_id, ([], ""))
        purpose = purposes[record_id]
        # The full text is read for a record the agent named for deep reading, with its reason,
        # which the card keeps. Any other record is read from its abstract: that is counted and
        # stated as a limit of its card, not hidden. Having a cell does not decide it.
        why_deep = deep.get(record_id)
        if why_deep is not None:
            sections, why_not = await _read_full_text(ctx, record)
        else:
            sections, why_not = None, NO_DEEP if ctx.settings.read_full_text else ""
        source = f"{record.abstract}\n\n{sections}" if sections else record.abstract

        def check(draft: CardDraft, trace: Any) -> list[str]:
            card = _build(card_id, record_id, draft, sections)
            return card_problems(card, source, exposures, outcomes, columns)

        result = await run_call(
            ctx,
            f"extract-{record_id}",
            role="stage",
            system=SYSTEM,
            task=_card_task(
                record,
                protocol,
                nonce_for(ctx, f"extract-{record_id}"),
                _column_units(ws, protocol),
                sections,
                (cells, f"{purpose.kind}: {purpose.reason}"),
            ),
            finish=Finish(CardDraft, check),
            call_options=reading_options(ctx),
        )
        if result.output is None:
            return result.reason
        if sections:
            read[record_id] = sections
        elif why_not:
            unread[record_id] = why_not
        card = _build(
            card_id,
            record_id,
            result.output,
            sections,
            f"{why_deep.kind}: {why_deep.reason}" if why_deep is not None else "",
            f"{purpose.kind}: {purpose.reason}",
        )
        live_events.emit_card_extracted(ctx, card, record)
        return card

    filled, stop = await _each(ctx, "extract", wanted, fill)
    # read in the order of ``wanted``, so the stored cards do not depend on which call ends first
    new = {r: card for r in wanted if isinstance(card := filled.get(r), Card)}
    failed = [
        {"record_id": r, "reason": why} for r in wanted if isinstance(why := filled.get(r), str)
    ]
    # A card of a record that is no longer included (a retraction) is dropped with the rest.
    kept = [c for c in cards if c.record_id not in new and c.record_id in included_set]
    # With no record included, the cards are stored empty: the map then shows cells no study fills.
    first = ws.get("cards") is None and not wanted
    if new or first or len(kept) != len([c for c in cards if c.record_id not in new]):
        # the text a card was read from is stored first, so no card is ever stored without it
        stored = (ws.get("fulltext") or {}).items()
        texts = {r: t for r, t in stored if r in included_set and r not in new}
        texts.update({r: t for r, t in read.items() if r in new})
        if texts or ws.get("fulltext") is not None:
            ws.put("fulltext", texts, Actor.code)
        # why each card of an abstract was not read from its full text, stored beside the cards
        kept_reasons = {
            r: why
            for r, why in (ws.get("fulltext_unread") or {}).items()
            if r in included_set and r not in new
        }
        ws.put("fulltext_unread", {**kept_reasons, **unread}, Actor.code)
        ws.put("cards", [c.model_dump(mode="json") for c in (*kept, *new.values())], Actor.agent)
    if stop is not None:  # the cards filled before a stop are kept
        raise stop

    async def support(record_id: str) -> tuple[QuoteSupport | None, ConceptMatch | None]:
        # the quote check and the concept check of a card are independent calls
        quote, match = await asyncio.gather(
            check_card(ctx, new[record_id], protocol),
            concept.check_card(ctx, new[record_id], protocol),
        )
        return quote, match

    checked, stop = await _each(ctx, "support", list(new), support)
    pairs = [checked[r] for r in new if r in checked]
    store_support(ws, [quote for quote, _ in pairs if quote is not None])
    concept.store_matches(ws, [match for _, match in pairs if match is not None])
    if stop is not None:
        raise stop
    return {"extracted": [c.card_id for c in new.values()], "failed": failed}


async def _each(
    ctx: Any, step: str, record_ids: list[str], call: Callable[[str], Awaitable[Any]]
) -> tuple[dict[str, Any], BaseException | None]:
    """Run ``call`` for each record at the same time, up to ``card_concurrency`` calls, and emit
    the progress of ``step`` each time one ends. Returns the results of the calls that ended, by
    record id, and what stopped the others (a spent budget, a cancelled run), if anything: the
    caller keeps what ended before it raises the stop."""
    gate = asyncio.Semaphore(ctx.settings.card_concurrency)
    ended: dict[str, Any] = {}
    running = 0
    peak_running = 0

    async def job(record_id: str) -> None:
        nonlocal running, peak_running
        async with gate:
            running += 1
            peak_running = max(peak_running, running)
            try:
                result = await call(record_id)
            finally:
                running -= 1
        ended[record_id] = result
        ctx.emit(
            CARD_PROGRESS,
            {
                "step": step,
                "done": len(ended),
                "total": len(record_ids),
                "record_id": record_id,
                "peak_running": peak_running,
            },
            summary=narrate(
                ctx,
                CARD_PROGRESS,
                f"cards {step}: {len(ended)} of {len(record_ids)}",
                done=len(ended),
                total=len(record_ids),
            ),
        )

    jobs = [asyncio.ensure_future(job(record_id)) for record_id in record_ids]
    try:
        await asyncio.gather(*jobs)
    except BaseException as exc:  # noqa: BLE001 - returned to the caller, who raises it
        for pending in jobs:
            pending.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        return ended, exc
    return ended, None


def included_records(ws: Workspace) -> set[str]:
    """The ids of the finally included records."""
    return set(_included_ids(ws))


def records_without_card(ws: Workspace) -> list[str]:
    """The finally included records that have no card yet, in the order of the screening."""
    have = {c["record_id"] for c in ws.get("cards") or []}
    return [r for r in _included_ids(ws) if r not in have]


def cards_pending(ws: Workspace) -> bool:
    """Whether the set needs initialization or still holds a card for an excluded record."""
    if ws.get("protocol") is None:
        return False
    have = {c["record_id"] for c in ws.get("cards") or []}
    included = set(_included_ids(ws))
    return ws.get("cards") is None or bool(have - included)


def check_cards(ws: Workspace) -> CheckResult:
    """Every stored card has an included source and is backed by the text read."""
    raw = ws.get("protocol")
    if raw is None:
        return CheckResult(False, "there is no protocol, so the cards cannot be checked")
    protocol = Protocol.model_validate(raw)
    exposures, outcomes = _concepts(protocol)
    columns = _exposure_columns(protocol)
    records = {r.record_id: r for r in (Record.model_validate(x) for x in ws.get("records") or [])}
    cards = [Card.model_validate(x) for x in ws.get("cards") or []]
    texts = ws.get("fulltext") or {}
    problems: list[str] = []
    if ws.get("cards") is None:
        return CheckResult(False, "the review has not recorded its evidence cards yet")
    included = set(_included_ids(ws))
    for card in cards:
        if card.record_id not in included:
            problems.append(
                f"{card.card_id}: its record {card.record_id} is excluded, so the card must go"
            )
            continue
        record = records.get(card.record_id)
        if record is None:
            problems.append(f"{card.card_id}: its record {card.record_id} is not stored")
            continue
        source = source_of(card, record, texts)
        problems += [
            f"{card.card_id}: {p}"
            for p in card_problems(card, source, exposures, outcomes, columns)
        ]
    if not problems:
        return CheckResult(True)
    shown = "; ".join(problems[:_SHOWN_PROBLEMS])
    more = len(problems) - _SHOWN_PROBLEMS
    reason = shown + (f"; and {more} more" if more > 0 else "")
    return CheckResult(False, reason)
