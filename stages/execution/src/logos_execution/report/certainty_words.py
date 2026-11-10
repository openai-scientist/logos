"""The plain sentence for a grade and for where the estimate lies against the margin.

The table follows the wording of Santesso et al. (2020) for the certainty of evidence: the sentence
gets weaker as the grade falls, and it never names a cause, because the data are observational. A
verdict record carries only the cell key; a stage that writes prose prints the sentence with its
own templates, filling ``{exposure}``, ``{outcome}`` and ``{direction}`` (``higher`` or ``lower``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

BEYOND = "beyond"
INSIDE = "inside"
CROSSING = "crossing"
POSITIONS = (BEYOND, INSIDE, CROSSING)

#: One sentence for each grade letter and position of the interval against the margin.
WORDS: dict[str, str] = {
    "A/beyond": "{exposure} is associated with {direction} {outcome}, and the difference exceeds "
    "the margin.",
    "B/beyond": "{exposure} is probably associated with {direction} {outcome}, and the difference "
    "exceeds the margin.",
    "C/beyond": "{exposure} may be associated with {direction} {outcome}, and the difference "
    "exceeds the margin.",
    "D/beyond": "It is uncertain whether {exposure} is associated with {direction} {outcome}.",
    "A/inside": "{exposure} is associated with little or no difference in {outcome}, within the "
    "margin.",
    "B/inside": "{exposure} is probably associated with little or no difference in {outcome}, "
    "within the margin.",
    "C/inside": "{exposure} may be associated with little or no difference in {outcome}, within "
    "the margin.",
    "D/inside": "It is uncertain whether {exposure} is associated with any difference in "
    "{outcome}.",
    "A/crossing": "{exposure} is associated with a difference in {outcome} that may be smaller or "
    "larger than the margin.",
    "B/crossing": "{exposure} is probably associated with a difference in {outcome} that may be "
    "smaller or larger than the margin.",
    "C/crossing": "{exposure} may be associated with a difference in {outcome} that may be "
    "smaller or larger than the margin.",
    "D/crossing": "It is uncertain whether {exposure} is associated with any difference in "
    "{outcome}.",
}


def position(estimate: Mapping[str, Any], sesoi: float) -> str:
    """Where the interval of ``estimate`` lies against the margin ``-sesoi`` to ``sesoi``:
    ``beyond`` (wholly past one side), ``inside`` (wholly between the sides) or ``crossing``."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    if low > sesoi or high < -sesoi:
        return BEYOND
    if -sesoi < low and high < sesoi:
        return INSIDE
    return CROSSING


def cell_key(letter: str, estimate: Mapping[str, Any], sesoi: float) -> str:
    """The key of the cell in ``WORDS`` for a grade letter (A to D) and an estimate."""
    return f"{letter}/{position(estimate, sesoi)}"
