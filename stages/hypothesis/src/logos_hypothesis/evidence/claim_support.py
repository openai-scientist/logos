"""Do the cards a hypothesis cites support the claim it makes? A concept groups several columns,
so a cell holds cards about other exposures of the bundle. Code counts the direction of each cited
effect against the prediction and asks the reviewer model, with the support check of the cards,
whether each quote supports the hypothesis's own claim. The answer is a known risk stored with the
hypothesis; it never refuses a hypothesis and never fails a run."""

from __future__ import annotations

from typing import Any

from .models import Protocol
from .support import _STOPS, Item, judge

#: How a cited effect reads against the predicted direction.
_SAME, _OPPOSITE, _OTHER = "same", "opposite", "other"
_SIGNED = {"> 0": "positive", "< 0": "negative"}
_WORDS = {"> 0": "positive", "< 0": "negative", "!= 0": "not zero", "≈ 0": "about zero"}


def cited_effects(
    cards: list[dict[str, Any]], card_ids: list[str], exposure: str, outcome: str
) -> list[tuple[str, int, dict[str, Any]]]:
    """Every effect of the cited cards for the pair, as (card id, 1-based effect number, effect),
    in card order."""
    found = []
    for card in sorted(cards, key=lambda c: c["card_id"]):
        if card["card_id"] not in card_ids:
            continue
        for number, effect in enumerate(card.get("effects") or [], start=1):
            if (effect["exposure"], effect["outcome"]) == (exposure, outcome):
                found.append((card["card_id"], number, effect))
    return found


def direction_against(prediction: str, direction: str) -> str:
    """``same``, ``opposite`` or ``other`` (null or mixed) for one effect against the prediction."""
    if direction == "mixed":
        return _OTHER
    if prediction in _SIGNED:
        if direction == "null":
            return _OTHER
        return _SAME if direction == _SIGNED[prediction] else _OPPOSITE
    if prediction == "!= 0":
        return _OPPOSITE if direction == "null" else _SAME
    return _SAME if direction == "null" else _OPPOSITE


def direction_counts(
    effects: list[tuple[str, int, dict[str, Any]]], prediction: str
) -> dict[str, int]:
    counts = {_SAME: 0, _OPPOSITE: 0, _OTHER: 0}
    for _, _, effect in effects:
        counts[direction_against(prediction, effect["direction"])] += 1
    return counts


def claim_of(protocol: Protocol, exposure: str, outcome: str, args: Any) -> str:
    """The hypothesis's own claim, written by code from its stored fields: its dataset columns, not
    the concept that groups them."""
    labels = {c.key: c.label for c in [*protocol.exposures, *protocol.outcomes]}
    variables = args.variables
    return "; ".join(
        [
            f"exposure {', '.join(variables.exposure) or labels.get(exposure, exposure)!r}",
            f"outcome {', '.join(variables.outcome) or labels.get(outcome, outcome)!r}",
            f"direction {_WORDS[args.prediction]}",
            f"statement {args.statement.strip()!r}",
        ]
    )


async def judge_cited(
    ctx: Any,
    name: str,
    claim: str,
    effects: list[tuple[str, int, dict[str, Any]]],
) -> list[dict[str, Any]] | str:
    """One verdict per cited effect against ``claim``, or the reason no verdict exists (the check
    is off, the model gave no valid answer). Errors that stop the run or the stage pass through."""
    if not effects:
        return []
    if not ctx.settings.check_quote_support:
        return "the quote-support check is turned off"
    items = [
        Item(str(i), claim, effect["quote"]) for i, (_, _, effect) in enumerate(effects, start=1)
    ]
    try:
        result = await judge(ctx, name, items)
    except _STOPS:
        raise
    except Exception as exc:  # noqa: BLE001 - no usable model is a gap of the check, not a failure
        return f"the claim check could not run: {type(exc).__name__}: {exc}"
    if result.output is None:
        return f"the claim check gave no valid answer: {result.reason}"
    by_id = {j.id: j for j in result.output.judgments}
    return [
        {
            "card_id": card_id,
            "effect": number,
            "verdict": by_id[str(i)].verdict,
            "reason": by_id[str(i)].reason,
        }
        for i, (card_id, number, _) in enumerate(effects, start=1)
    ]


def support_summary(
    effects: list[tuple[str, int, dict[str, Any]]],
    prediction: str,
    verdicts: list[dict[str, Any]] | str | None,
) -> dict[str, Any]:
    """What is stored with a hypothesis: the direction counts of code, and the verdicts or the
    reason there are none."""
    summary: dict[str, Any] = {
        "directions": direction_counts(effects, prediction),
        "judged": isinstance(verdicts, list),
        "verdicts": verdicts if isinstance(verdicts, list) else [],
    }
    if isinstance(verdicts, str):
        summary["gap"] = verdicts[:300]
    return summary


def supported_effects(summary: dict[str, Any]) -> set[tuple[str, int]]:
    """The (card id, effect number) pairs whose quote supports the claim."""
    return {(v["card_id"], v["effect"]) for v in summary["verdicts"] if v["verdict"] == "supports"}


def all_refuted(summary: dict[str, Any]) -> bool:
    """True when the claim was judged, at least one cited effect was, and every answer is ``no``.
    A claim that cites no effect is not refuted by anything."""
    verdicts = summary["verdicts"]
    return summary["judged"] and bool(verdicts) and all(v["verdict"] == "no" for v in verdicts)


def sentence(summary: dict[str, Any]) -> str:
    """The counts in plain words for the researcher, from the summary alone."""
    seen = summary["directions"]
    text = (
        f"{seen['same']} cited effects as expected, {seen['opposite']} opposite, "
        f"{seen['other']} other"
    )
    if not summary["judged"]:
        return text + "; quotes not checked against the claim"
    counts = {"supports": 0, "partial": 0, "no": 0}
    for v in summary["verdicts"]:
        counts[v["verdict"]] += 1
    return (
        f"{text}; quotes {counts['supports']} support, {counts['partial']} partial, "
        f"{counts['no']} no"
    )
