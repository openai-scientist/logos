"""Does the quote of an effect support what its card says? One model call per card. Code already
proves that a quote is in the abstract and that the numbers are in it; this check asks the
reviewer model whether the passage says what the card claims (same exposure and outcome, same
direction, same population, same size). The answer is stored beside the card, and an effect
judged "no" places no study in a cell of the evidence map. It never drops a card and never fails a
run; a call that gives no valid answer is a recorded gap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from logos_engine import (
    BudgetExhausted,
    Finish,
    ProviderUnavailable,
    RunInterrupted,
    StageCapReached,
    run_call,
)
from logos_engine.agent import AgentResult, Trace
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis.framing import RULE, frame, nonce_for

from . import construct
from .models import Card, EffectSupport, Protocol, QuoteSupport, concept_direction
from .reading import reading_options

#: The longest reason a judgment may give, in characters.
MAX_REASON = 200
_SHOWN = 6
#: Errors that stop the run or the stage; the check never swallows them.
_STOPS = (RunInterrupted, ProviderUnavailable, BudgetExhausted, StageCapReached)

SYSTEM = (
    f"""\
You check whether quotes support claims. Each item of the task has a claim that an evidence card
makes about a study and a quote copied from that study's abstract. Judge only from the quote;
never add what it does not say. An item may also give the study's own words for the exposure and
the outcome, which code found in the same abstract: when the quote reports the result without
naming one side, read that side from those words; they never add a direction, a population or a
number. Answer by calling finish with one judgment per item.

Rules, all checked by code:
- The judgments have exactly the ids of the task: each once, none missing, none extra.
- verdict is supports, partial or no.
- supports: the quote states the claim: the same exposure and outcome, the same direction, the
  same population and the same size with the same unit.
- partial: the quote bears on the claim, but the claim says more or something different in one
  detail: a stronger word (a cause where the quote reports an association), a wider or narrower
  population, a different unit, or a number the quote does not give.
- no: the quote contradicts the claim (for example the opposite direction) or says nothing about
  it.
- reason is one short sentence of at most {MAX_REASON} characters that names what decided the
  verdict.

"""
    + RULE
)


@dataclass(frozen=True)
class Item:
    """One claim and the passage offered for it."""

    id: str
    claim: str
    quote: str
    #: The study's own words for the exposure and the outcome, found in the same abstract.
    sides: str = ""


class _Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    verdict: Literal["supports", "partial", "no"]
    reason: str = Field(min_length=1, max_length=MAX_REASON)


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judgments: list[_Judgment]


def _problems(answer: _Answer, expected: list[str]) -> list[str]:
    got = [j.id for j in answer.judgments]
    problems: list[str] = []
    if missing := [i for i in expected if i not in got]:
        problems.append(f"no judgment for: {missing[:_SHOWN]}")
    if extra := sorted({i for i in got if i not in expected}):
        problems.append(f"judgments for ids that are not in the task: {extra[:_SHOWN]}")
    if repeated := sorted({i for i in got if got.count(i) > 1}):
        problems.append(f"more than one judgment for: {repeated[:_SHOWN]}")
    return problems


async def judge(
    ctx: Any, name: str, items: list[Item], *, role: str = "review"
) -> AgentResult[_Answer]:
    """One call that judges every item. The quotes are framed as text from outside."""
    ids = [item.id for item in items]
    nonce = nonce_for(ctx, name)
    task = {
        "items": [
            {
                "id": item.id,
                "claim": item.claim,
                "quote": frame(item.quote, nonce),
                **({"study_words": frame(item.sides, nonce)} if item.sides else {}),
            }
            for item in items
        ]
    }

    def check(answer: _Answer, trace: Trace) -> list[str]:
        return _problems(answer, ids)

    return await run_call(
        ctx,
        name,
        role=role,
        system=SYSTEM,
        task=task,
        finish=Finish(_Answer, check),
        call_options=reading_options(ctx),
    )


def _side(protocol: Protocol, side: str, key: str) -> str:
    """One side of the claim as the review defines it (``construct.definition``): the PECO line
    and the concept, with its terms, never the column label alone."""
    defined = construct.definition(protocol)[side]
    concept = next((c for c in defined["concepts"] if c["key"] == key), None)
    if concept is None:
        return repr(key)
    named = ", ".join([concept["label"], *concept["also"]])
    return f"{defined['peco']!r} ({named})"


def claim_text(effect_index: int, card: Card, protocol: Protocol) -> str:
    """What the card says about one effect, written by code from the stored fields."""
    effect = card.effects[effect_index]
    parts = [
        f"exposure {_side(protocol, 'exposure', effect.exposure)}, "
        f"outcome {_side(protocol, 'outcome', effect.outcome)}",
        f"direction {effect.direction}"
        + (
            f" for {effect.exposure_text!r}, the low end of the exposure, so "
            f"{concept_direction(effect)} as the exposure rises"
            if effect.exposure_low_end
            else ""
        ),
        f"measure {effect.measure}",
    ]
    for label, number in (
        ("value", effect.value),
        ("ci_low", effect.ci_low),
        ("ci_high", effect.ci_high),
    ):
        if number is not None:
            parts.append(f"{label} {number:g}")
    population = (card.population.value or "").strip()
    parts.append(f"population {population!r}" if population else "population not reported")
    return "; ".join(parts)


def _gap(card: Card, reason: str) -> QuoteSupport:
    return QuoteSupport(card_id=card.card_id, checked=False, gap=reason[:300])


async def check_card(ctx: Any, card: Card, protocol: Protocol) -> QuoteSupport | None:
    """The support check of one card; ``None`` for a card with no effect. A check that is turned
    off, has no model or gets no valid answer is recorded as a gap."""
    if not card.effects:
        return None
    if not ctx.settings.check_quote_support:
        return _gap(card, "the quote-support check is turned off")
    items = [
        Item(
            str(i),
            claim_text(i - 1, card, protocol),
            effect.quote,
            f"exposure: {effect.exposure_text}; outcome: {effect.outcome_text}",
        )
        for i, effect in enumerate(card.effects, start=1)
    ]
    try:
        result = await judge(ctx, f"support-{card.card_id}", items)
    except _STOPS:
        raise
    except Exception as exc:  # noqa: BLE001 - no usable model is a gap of the card, not a failure
        return _gap(card, f"the support check could not run: {type(exc).__name__}: {exc}")
    if result.output is None:
        return _gap(card, f"the support check gave no valid answer: {result.reason}")
    by_id = {j.id: j for j in result.output.judgments}
    return QuoteSupport(
        card_id=card.card_id,
        checked=True,
        effects=[
            EffectSupport(
                effect=int(item.id), verdict=by_id[item.id].verdict, reason=by_id[item.id].reason
            )
            for item in items
        ],
    )


def store_support(ws: Workspace, results: list[QuoteSupport]) -> None:
    """Store the support checks ``results``, replacing earlier ones of the same card."""
    if not results:
        return
    new = {r.card_id for r in results}
    kept = [s for s in ws.get("quote_support") or [] if s["card_id"] not in new]
    ws.put("quote_support", [*kept, *(r.model_dump(mode="json") for r in results)], Actor.code)
