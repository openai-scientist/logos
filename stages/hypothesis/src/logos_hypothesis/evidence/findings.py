"""What the included papers found, one line each, checked by code.

A finding restates one reported effect of a card: the claim in the words of the study's own
exposure and outcome, the quote, the size with its sign, the design and the population. Code
writes the claim from the effect and keeps a finding only when its quote is a sentence of the
paper's abstract, so nothing a reader sees as "what the paper found" is a model's paraphrase.
A card whose effect fails the check keeps its card; the effect is counted as left out and the
summary says so. A finding that names a rival mechanism reaches the rivals through its card id,
and its size reaches the margin through the card the margin's suggestion cites."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from logos_contract.artifacts.hypothesis import EvidenceFinding
from logos_engine.quotes import normalise_quote

from logos_hypothesis.evidence.models import Card, Concept, Effect, Record

_VERBS = {
    "positive": "goes with higher",
    "negative": "goes with lower",
    "null": "shows no difference in",
    "mixed": "shows mixed results for",
}


def _label(concepts: Sequence[Concept], key: str) -> str:
    return next((c.label for c in concepts if c.key == key), key)


def claim_of(effect: Effect, concepts: Sequence[Concept]) -> str:
    """The effect as one sentence, in the study's own words for what it measured when it gave
    them, else the labels of the protocol's concepts."""
    exposure = effect.exposure_text or _label(concepts, effect.exposure)
    outcome = effect.outcome_text or _label(concepts, effect.outcome)
    if effect.kind == "descriptive":
        return f"{outcome} among {exposure}"
    return f"{exposure}: {_VERBS[effect.direction]} {outcome}"


def quote_backed(quote: str, abstract: str) -> bool:
    """Whether the quote is in the abstract, as code reads a quote everywhere."""
    wanted = normalise_quote(quote)
    return bool(wanted) and wanted in normalise_quote(abstract)


def source_of(card: Card, record: Record, texts: Mapping[str, str] | None) -> str:
    """The text a card's quotes are checked against: the abstract, and for a card read from a full
    text also the methods and results stored for its record."""
    if card.scope == "full_text":
        return f"{record.abstract}\n\n{(texts or {}).get(card.record_id, '')}"
    return record.abstract


def of_cards(
    cards: Sequence[Card],
    records: Mapping[str, Record],
    concepts: Sequence[Concept],
    texts: Mapping[str, str] | None = None,
) -> tuple[list[EvidenceFinding], int]:
    """The findings of the cards, and how many effects were left out because their quote is not in
    the source text of the paper (or the paper is unknown). ``texts`` holds the stored full-text
    sections by record id."""
    found: list[EvidenceFinding] = []
    left_out = 0
    for card in cards:
        record = records.get(card.record_id)
        for number, effect in enumerate(card.effects, start=1):
            if record is None or not quote_backed(effect.quote, source_of(card, record, texts)):
                left_out += 1
                continue
            found.append(
                EvidenceFinding(
                    finding_id=f"{card.card_id}#{number}",
                    card_id=card.card_id,
                    claim=claim_of(effect, concepts),
                    quote=effect.quote,
                    measure=effect.measure,
                    value=effect.value,
                    ci_low=effect.ci_low,
                    ci_high=effect.ci_high,
                    direction=effect.direction,
                    unit=effect.unit,
                    design=card.design.value or None,
                    population=effect.result_population or card.population.value or None,
                )
            )
    return found, left_out


def summary_of(
    sources: Sequence[str],
    identified: int,
    included: int,
    found: Sequence[EvidenceFinding],
    left_out: int,
) -> str:
    """One sentence: what was searched, what was included and what the papers found."""
    where = f"{len(sources)} source{'s' if len(sources) != 1 else ''}"
    named = f" ({', '.join(sources)})" if sources else ""
    counts = Counter(f.direction for f in found)
    said = ", ".join(f"{n} {direction}" for direction, n in counts.items())
    sentence = (
        f"Searched {identified} records in {where}{named}; included {included} "
        f"paper{'s' if included != 1 else ''}; what they found: "
        f"{said or 'no effect was reported'}."
    )
    if left_out:
        sentence += (
            f" {left_out} finding{' was' if left_out == 1 else 's were'} left out because "
            "the quote is not in the abstract."
        )
    return sentence
