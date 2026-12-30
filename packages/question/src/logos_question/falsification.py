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
_MARGIN = "the smallest difference that matters, which the design stage sets"


def _moves(x: str, y: str, way: str, causal: bool, no: bool = False) -> str:
    """How ``y`` goes with ``x`` in words; only a causal claim says that ``x`` does it."""
    if causal:
        verb = {"": "change", "up": "raise", "down": "lower"}[way]
        return f"{x} does not {verb} {y}" if no else f"{x} {verb}s {y}"
    if not way:
        return f"{y} does not differ by {x}" if no else f"{y} varies with {x}"
    verb = {"up": "higher", "down": "lower"}[way]
    return f"{y} is {'not ' if no else ''}{verb} where {x} is higher"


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
    x, y = ", ".join(left), ", ".join(right)
    value = (sesoi or {}).get("value")
    metric = _AT_DESIGN if value is None else str(sesoi["metric"])  # type: ignore[index]
    least = _MARGIN if value is None else f"{value} ({metric})"
    if prediction == "≈ 0":
        out: dict[str, Any] = {
            "text": f"Wrong if {_moves(x, y, '', causal)} by more than {least}.",
            "zone": [None, None],
            "unit": metric,
        }
        return out if value is None else {**out, "within": [-value, value]}
    if prediction in ("< size", "> -size"):
        up = prediction == "< size"
        limit = None if value is None else (value if up else -value)
        return {
            "text": f"Wrong if {_moves(x, y, 'up' if up else 'down', causal)} by {least} or more.",
            "zone": [limit, None] if up else [None, limit],
            "unit": metric,
        }
    way, zone = {
        "> 0": ("up", [None, 0.0]),
        "< 0": ("down", [0.0, None]),
        "!= 0": ("", [0.0, 0.0]),
    }[prediction]
    small = "A difference too small to matter" if value is None else f"A difference up to {least}"
    # two results, never one: a small rise does not refute "it rises", it is too small to act on
    return {
        "text": f"Wrong if {_moves(x, y, way, causal, no=True)}. {small} would not change the "
        "decision.",
        "zone": zone,
        "unit": metric,
    }
