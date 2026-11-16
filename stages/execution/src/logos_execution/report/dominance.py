"""The sentences that state a dominance analysis, and the wording grid they must pass.

A weight says how much variance a block adds to the fit, not what the block does to the outcome.
So the text uses no word that states a cause, says "cannot be told apart" for blocks whose
intervals overlap, and always states the share of the outcome that the blocks leave unexplained.
Every number is printed from the result."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from logos_tables.dominance import HIGH, LOW

#: The level of the percentile interval of a weight, as the answer of the table computes it.
INTERVAL_LEVEL = f"{(HIGH - LOW) / 100:.0%}"
#: The words that state a cause. A sentence about a dominance weight uses none of them.
CAUSAL_WORDS = re.compile(
    r"\b(caus\w*|driv\w*|drov\w*|determin\w*|produc\w*|trigger\w*|influenc\w*|affect\w*|"
    r"impact\w*|increas\w*|decreas\w*|reduc\w*|rais\w*|improv\w*|because|due to|"
    r"responsible for|lead(?:s|ing)? to|led to|result(?:s|ed|ing)? in)\b",
    re.IGNORECASE,
)
#: The phrase that states two blocks have no reliable order.
UNCERTAIN_PHRASE = "cannot be told apart"
#: The word that states the part of the outcome the blocks leave out.
UNEXPLAINED = "unexplained"


def uncertain_pairs(blocks: list[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """The pairs of blocks next to each other in weight order whose intervals overlap."""
    ranked = sorted(blocks, key=lambda b: b["weight"], reverse=True)
    return [
        (above["name"], below["name"])
        for above, below in zip(ranked, ranked[1:], strict=False)
        if below["ci_high"] >= above["ci_low"]
    ]


def wording_problem(text: str, *, uncertain: bool, whole: bool = True) -> str | None:
    """Why a dominance text breaks the grid, or None. ``uncertain`` says that some rank is not
    reliable; ``whole`` says that the text is the full statement, which must give the share
    left unexplained (a one-sentence proposal holds no number and is not asked for it)."""
    if found := CAUSAL_WORDS.search(text):
        return f"'{found.group(0)}' states a cause; a weight says how much variance a block adds"
    if uncertain and UNCERTAIN_PHRASE not in text:
        return f"a rank is not reliable, so the text must say the blocks {UNCERTAIN_PHRASE}"
    if whole and UNEXPLAINED not in text.lower():
        return "the text must state the share of the outcome that stays unexplained"
    return None


def dominance_text(result: Mapping[str, Any]) -> str:
    """The statement of one dominance result: fit, unexplained share, the largest weight and the
    blocks whose order the data cannot show. Raises ``ValueError`` if the text breaks the grid."""
    blocks = result["blocks"]
    top = max(blocks, key=lambda b: b["weight"])
    pairs = uncertain_pairs(blocks)
    r2 = result["r2"]
    text = (
        f"The blocks together reach R squared {r2:.3g} on {result['n_rows']} exploration rows; "
        f"the unexplained share is {1 - r2:.3g}. The block with the largest weight is "
        f"{top['name']} ({top['weight']:.3g}, {INTERVAL_LEVEL} interval [{top['ci_low']:.3g}, "
        f"{top['ci_high']:.3g}])."
    )
    for above, below in pairs:
        text += f" {above} and {below} {UNCERTAIN_PHRASE}."
    if problem := wording_problem(text, uncertain=bool(pairs)):
        raise ValueError(problem)
    return text
