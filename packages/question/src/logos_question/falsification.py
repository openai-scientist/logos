"""What would show a hypothesis wrong, computed by code from its prediction, its columns and the
smallest effect of interest; no model writes it.

The smallest effect of interest comes first from the decision the answer serves (the
least change that would make someone act differently), then from a published effect; a published
effect is what others found, not the least that matters, and is often inflated, so it is never
the default. It never moves the zone that refutes a direction, which stops at zero: the text says
apart which results are in the predicted direction but too small to act on. Without one the text
names the margin the design stage sets. Only a causal claim names an effect; any other names the
association, so the words claim no more than the ceiling."""

from __future__ import annotations

from typing import Any

#: The two columns of a pair, by family: the side that predicts and the side predicted. A family
#: missing here (``predict``, ``other``) states its refutation in words.
PAIRS: dict[str, tuple[str, str]] = {
    "effect": ("exposure", "outcome"),
    "associate": ("x", "y"),
    "compare": ("group", "measure"),
}
_AT_DESIGN = "the unit of the effect set at design"
_MARGIN = "the smallest effect of interest, which the design stage sets"


def pair(family: str, columns: dict[str, list[str]]) -> tuple[list[str], list[str]] | None:
    """The two sides of the pair, or None when the family has none or a side is empty."""
    if family not in PAIRS:
        return None
    # the same two sides under another family's names read as well: a group is an exposure
    for one, other in (PAIRS[family], *PAIRS.values()):
        if (left := columns.get(one)) and (right := columns.get(other)):
            return left, right
    # and one side under each family's name ("group" and "outcome") is still one pair
    lefts, rights = (
        [columns[names[side]] for names in PAIRS.values() if columns.get(names[side])]
        for side in (0, 1)
    )
    return (lefts[0], rights[0]) if len(lefts) == len(rights) == 1 else None


def falsification(
    prediction: str,
    left: list[str],
    right: list[str],
    sesoi: dict[str, Any] | None = None,
    causal: bool = False,
) -> dict[str, Any]:
    """The result that would show the claim wrong: ``text``, the ``zone`` of the effect that
    refutes it (a None end is open) and its ``unit``. A claim of no effect (``≈ 0``) has no single
    zone: its bounds are in ``within``."""
    effect = (
        f"the effect of {', '.join(left)} on {', '.join(right)}"
        if causal
        else f"the association of {', '.join(left)} with {', '.join(right)}"
    )
    value = (sesoi or {}).get("value")
    metric = _AT_DESIGN if value is None else str(sesoi["metric"])  # type: ignore[index]
    least = _MARGIN if value is None else f"{value} ({metric})"
    if prediction == "≈ 0":
        out: dict[str, Any] = {
            "text": f"The claim is wrong if {effect} is larger in size than {least}.",
            "zone": [None, None],
            "unit": metric,
        }
        return out if value is None else {**out, "within": [-value, value]}
    if prediction in ("< size", "> -size"):
        up = prediction == "< size"
        limit = None if value is None else (value if up else -value)
        return {
            "text": f"The claim is wrong if {effect} is at least {least} on the "
            f"{'positive' if up else 'negative'} side.",
            "zone": [limit, None] if up else [None, limit],
            "unit": metric,
        }
    wrong, held, zone = {
        "> 0": ("zero or below zero", "above zero but not above", [None, 0.0]),
        "< 0": ("zero or above zero", "below zero but not larger in size than", [0.0, None]),
        "!= 0": ("zero", "other than zero but not larger in size than", [0.0, 0.0]),
    }[prediction]
    # two results, never one: a small rise does not refute "it rises", it is too small to act on
    return {
        "text": f"The claim is wrong if {effect} is {wrong}. If it is {held} {least}, the claim "
        "holds but the difference is too small to change the decision.",
        "zone": zone,
        "unit": metric,
    }
