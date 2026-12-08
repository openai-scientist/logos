"""Does an effect measure the concepts of the protocol that its card places it under? One model
call per card. The card extraction maps the study's own words for the exposure and the outcome to
a concept key; this check asks the reviewer model whether those words name the same construct as
the concept or another one (a group of people, a mediator, a neighbouring variable). The answer is
stored beside the card. An effect judged "different" places no study in a cell of the evidence
map; one judged "indirect" (the same construct, measured another way or by an intervention) is
placed with an indirect label and a lower certainty. It never drops a card and never fails a run;
a call that gives no valid answer is a recorded gap, and its effects stay placed."""

from __future__ import annotations

from typing import Any, Literal

from logos_engine import (
    BudgetExhausted,
    Finish,
    ProviderUnavailable,
    RunInterrupted,
    StageCapReached,
    run_call,
)
from logos_engine.agent import Trace
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis.evidence.reading import reading_options
from logos_hypothesis.framing import RULE, frame, nonce_for

from . import construct
from .models import Card, Concept, ConceptMatch, EffectConcept, Protocol

#: The longest reason a judgment may give, in characters.
MAX_REASON = 200
_SHOWN = 6
#: Errors that stop the run or the stage; the check never swallows them.
_STOPS = (RunInterrupted, ProviderUnavailable, BudgetExhausted, StageCapReached)
#: Where the stage keeps the answers, one entry per card.
CONCEPT_MATCH = "concept_match"

SYSTEM = (
    f"""\
You check whether a study measured the concepts a review files it under. Each item of the task
names an exposure concept and an outcome concept of the review, the study's own words for the
exposure and the outcome of one result, and the quote of that result from the study's abstract.
The task's constructs say what each side means in this review: judge against that meaning, never
against a column label. Judge only from these; never add what they do not say. Code found the
study's own words in the same abstract, so when the quote reports the result without naming one
side, that side is the study's words for it. Answer by calling finish with one judgment per item.

Rules, all checked by code:
- The judgments have exactly the ids of the task: each once, none missing, none extra.
- verdict is same, narrower, indirect or different.
- same: the study's exposure measures the exposure concept and its outcome measures the outcome
  concept, in other words or with another scale.
- narrower: both are measured, but one side is a special case that lies inside its concept: every
  value the study measures is also a value of the concept (full-time remote work for work
  arrangement, years of Python for years of programming).
- indirect: a proxy, intervention, neighbouring measure or different population can inform the
  question when the study gives a bridge to the construct or mechanism. Name the bridge. Set
  size_transferable to true only when the bridge carries the magnitude as well as the prediction.
- different: the study gives no such bridge, or the quote and study words do not show the result.
- reason is one short sentence of at most {MAX_REASON} characters that names what decided the
  verdict.

"""
    + RULE
)


class _Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    verdict: Literal["same", "narrower", "indirect", "different"]
    reason: str = Field(min_length=1, max_length=MAX_REASON)
    size_transferable: bool = False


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


def _named(concept: Concept | None, key: str) -> str:
    if concept is None:
        return key
    return f"{concept.label} (also: {', '.join(concept.terms)})" if concept.terms else concept.label


def _gap(card: Card, reason: str) -> ConceptMatch:
    return ConceptMatch(card_id=card.card_id, checked=False, gap=reason[:300])


async def check_card(ctx: Any, card: Card, protocol: Protocol) -> ConceptMatch | None:
    """The concept check of one card; ``None`` for a card with no effect. A check that is turned
    off, has no model or gets no valid answer is recorded as a gap."""
    if not card.effects:
        return None
    if not ctx.settings.check_concept_match:
        return _gap(card, "the concept check is turned off")
    concepts = {c.key: c for c in [*protocol.exposures, *protocol.outcomes]}
    name = f"concept-{card.card_id}"
    nonce = nonce_for(ctx, name)
    ids = [str(n) for n in range(1, len(card.effects) + 1)]
    task = {
        "constructs": construct.definition(protocol),
        "inclusion": protocol.inclusion,
        "population": protocol.peco.population,
        "study_population": frame(
            card.population.quote or card.population.value or "not given", nonce
        ),
        "items": [
            {
                "id": str(n),
                "exposure_concept": _named(concepts.get(e.exposure), e.exposure),
                "outcome_concept": _named(concepts.get(e.outcome), e.outcome),
                "study_exposure": frame(e.exposure_text or "not given", nonce),
                "study_outcome": frame(e.outcome_text or "not given", nonce),
                "quote": frame(e.quote, nonce),
            }
            for n, e in enumerate(card.effects, start=1)
        ],
    }

    def check(answer: _Answer, trace: Trace) -> list[str]:
        return _problems(answer, ids)

    try:
        result = await run_call(
            ctx,
            name,
            role="review",
            system=SYSTEM,
            task=task,
            finish=Finish(_Answer, check),
            call_options=reading_options(ctx),
        )
    except _STOPS:
        raise
    except Exception as exc:  # noqa: BLE001 - no usable model is a gap of the card, not a failure
        return _gap(card, f"the concept check could not run: {type(exc).__name__}: {exc}")
    if result.output is None:
        return _gap(card, f"the concept check gave no valid answer: {result.reason}")
    by_id = {j.id: j for j in result.output.judgments}
    return ConceptMatch(
        card_id=card.card_id,
        checked=True,
        effects=[
            EffectConcept(
                effect=int(judged.id),
                verdict=judged.verdict,
                reason=judged.reason,
                size_transferable=(
                    judged.size_transferable if judged.verdict == "indirect" else None
                ),
            )
            for judged in (by_id[i] for i in ids)
        ],
    )


def store_matches(ws: Workspace, results: list[ConceptMatch]) -> None:
    """Store the concept checks ``results``, replacing earlier ones of the same card."""
    if not results:
        return
    new = {r.card_id for r in results}
    with ws.exclusive():
        kept = [s for s in ws.get(CONCEPT_MATCH) or [] if s["card_id"] not in new]
        ws.put(CONCEPT_MATCH, [*kept, *(r.model_dump(mode="json") for r in results)], Actor.code)
