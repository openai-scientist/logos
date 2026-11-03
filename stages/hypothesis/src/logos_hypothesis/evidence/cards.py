"""Structured cards: one model call per included record fills a card from the abstract. Code sets
the ids and the scope and proves every quote and every number against the abstract."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, Tool, run_call
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from logos_engine.quotes import normalise_quote
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis.framing import RULE, frame, nonce_for

from .models import Card, Effect, Protocol, Quoted, Record, Screening
from .support import check_cards_support

EXTRACT = ActionType(name="hypothesis.extract_cards", group=ActionGroup.object_drafting)

#: The Quoted fields of a card, in the order the problems are listed.
_QUOTED_FIELDS = ("population", "setting", "design", "sample_size")
_SHOWN_PROBLEMS = 6
_TOLERANCE = 1e-9

_NUMBER = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)",
)

SYSTEM = f"""\
You fill one evidence card from the title and abstract of one study. Use only the abstract; never
add what it does not say. Answer by calling finish.

Rules, all checked by code:
- population, setting, design and sample_size each have a value and a quote. Give both, or leave
  both empty (null) when the abstract does not report it.
- A quote is copied from the abstract word for word. Do not paraphrase, join two passages or
  change a number.
- effects lists each reported result of an exposure on an outcome. exposure is a key of a concept
  of kind "exposure" and outcome a key of a concept of kind "outcome" in the task; use no other
  key. Skip a result that fits no pair.
- Each effect has a measure (for example "odds ratio", "mean difference", "correlation"), a
  direction (positive, negative, null or mixed), and a quote copied from the abstract.
- value, ci_low and ci_high are numbers that appear in that effect's quote. If the quote says
  "decreased by 0.3", the value may be -0.3. Leave a number null when the abstract does not give it.
- An abstract with no effect gives an empty effects list.

{RULE} A quote never contains a marker."""


class CardDraft(BaseModel):
    """What the model fills; code adds the card id, the record id and the scope."""

    model_config = ConfigDict(extra="forbid")

    population: Quoted = Field(default_factory=Quoted)
    setting: Quoted = Field(default_factory=Quoted)
    design: Quoted = Field(default_factory=Quoted)
    sample_size: Quoted = Field(default_factory=Quoted)
    effects: list[Effect] = Field(default_factory=list)


class ExtractArgs(BaseModel):
    record_ids: list[str] = Field(
        default_factory=list,
        description="Records to extract; empty means every included record without a card.",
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


def card_problems(card: Card, abstract: str, exposures: set[str], outcomes: set[str]) -> list[str]:
    """Why a card is not backed by its abstract or names a concept in the wrong role (empty when
    it is neither)."""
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
    for i, effect in enumerate(card.effects, start=1):
        for role, key, allowed in (
            ("exposure", effect.exposure, exposures),
            ("outcome", effect.outcome, outcomes),
        ):
            if key not in allowed:
                problems.append(
                    f"effect {i}: {role} {key!r} is not an {role} key; use one of {sorted(allowed)}"
                )
        if not _found(effect.quote, source):
            problems.append(
                f"effect {i}: quote {effect.quote[:80]!r} is not in the abstract word for word"
            )
            continue
        tokens = numbers_in(effect.quote)
        for label, number in (
            ("value", effect.value),
            ("ci_low", effect.ci_low),
            ("ci_high", effect.ci_high),
        ):
            if number is not None and not _in_quote(number, tokens):
                problems.append(f"effect {i}: {label} {number:g} is not in its quote")
    return problems


def _concepts(protocol: Protocol) -> tuple[set[str], set[str]]:
    return {c.key for c in protocol.exposures}, {c.key for c in protocol.outcomes}


def _included_ids(ws: Workspace) -> list[str]:
    return [
        s.record_id
        for s in (Screening.model_validate(x) for x in ws.get("screening") or [])
        if s.include
    ]


def _card_task(record: Record, protocol: Protocol, nonce: str) -> dict[str, Any]:
    return {
        "title": frame(record.title, nonce),
        "abstract": frame(record.abstract, nonce),
        "review_population": protocol.peco.population,
        "concepts": [
            {"key": c.key, "label": c.label, "kind": kind}
            for kind, group in (("exposure", protocol.exposures), ("outcome", protocol.outcomes))
            for c in group
        ],
    }


def _build(card_id: str, record_id: str, draft: CardDraft) -> Card:
    return Card(card_id=card_id, record_id=record_id, scope="abstract", **dict(draft))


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
    have = {c.record_id for c in cards}
    if args.record_ids:
        outside = [r for r in args.record_ids if r not in included]
        if outside:
            return {"error": f"these records are not finally included: {outside}"}
        wanted = list(dict.fromkeys(args.record_ids))
    else:
        wanted = [r for r in included if r not in have]
    exposures, outcomes = _concepts(protocol)
    new: dict[str, Card] = {}
    failed: list[dict[str, str]] = []
    for record_id in wanted:
        record = records.get(record_id)
        if record is None:
            failed.append({"record_id": record_id, "reason": "the record is not stored"})
            continue
        card_id = f"card-{record_id}"

        def check(draft: CardDraft, trace: Any, _id: str = card_id, _rec: Record = record):
            card = _build(_id, _rec.record_id, draft)
            return card_problems(card, _rec.abstract, exposures, outcomes)

        result = await run_call(
            ctx,
            f"extract-{record_id}",
            role="stage",
            system=SYSTEM,
            task=_card_task(record, protocol, nonce_for(ctx, f"extract-{record_id}")),
            finish=Finish(CardDraft, check),
        )
        if result.output is None:
            failed.append({"record_id": record_id, "reason": result.reason})
            continue
        new[record_id] = _build(card_id, record_id, result.output)
    # A card of a record that is no longer included (a retraction) is dropped with the rest.
    kept = [c for c in cards if c.record_id not in new and c.record_id in included_set]
    if new or len(kept) != len([c for c in cards if c.record_id not in new]):
        ws.put("cards", [c.model_dump(mode="json") for c in (*kept, *new.values())], Actor.agent)
    if new:
        await check_cards_support(ctx, ws, list(new.values()), protocol)
    return {"extracted": [c.card_id for c in new.values()], "failed": failed}


def card_tools() -> list[HarnessTool]:
    tool = Tool(
        "extract_cards",
        "Fill an evidence card from the abstract of each finally included record. With no "
        "record_ids it covers every included record that has no card yet.",
        ExtractArgs,
        _extract,
    )
    return [HarnessTool(tool, EXTRACT.name)]


def extract_call(ws: Workspace) -> tuple[str, ExtractArgs] | None:
    """The extraction of every included record that has no card: the call the tool makes with no
    record ids."""
    if ws.get("protocol") is None:
        return None
    have = {c["record_id"] for c in ws.get("cards") or []}
    included = _included_ids(ws)
    stale = any(r not in included for r in have)
    return (
        ("extract_cards", ExtractArgs()) if stale or any(r not in have for r in included) else None
    )


def check_cards(ws: Workspace) -> CheckResult:
    """Every finally included record has a card and every card is backed by its abstract."""
    raw = ws.get("protocol")
    if raw is None:
        return CheckResult(False, "there is no protocol, so the cards cannot be checked")
    exposures, outcomes = _concepts(Protocol.model_validate(raw))
    records = {r.record_id: r for r in (Record.model_validate(x) for x in ws.get("records") or [])}
    cards = [Card.model_validate(x) for x in ws.get("cards") or []]
    have = {c.record_id for c in cards}
    problems: list[str] = []
    missing = [r for r in _included_ids(ws) if r not in have]
    if missing:
        problems.append(f"included records without a card: {missing}")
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
        problems += [
            f"{card.card_id}: {p}"
            for p in card_problems(card, record.abstract, exposures, outcomes)
        ]
    if not problems:
        return CheckResult(True)
    shown = "; ".join(problems[:_SHOWN_PROBLEMS])
    more = len(problems) - _SHOWN_PROBLEMS
    return CheckResult(False, shown + (f"; and {more} more" if more > 0 else ""))
