"""What would show a hypothesis wrong, computed by code from its prediction, its columns and the
smallest effect of interest; no model writes it.

The smallest effect of interest comes first from the decision the answer serves (phase 0: the
least change that would make someone act differently), then from a published effect; a published
effect is what others found, not the least that matters, and is often inflated, so it is never
the default. Without one the zone stops at zero and the text names the margin the design stage
sets. Only a causal claim names an effect; any other names the association, so the words claim no
more than the ceiling."""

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
    left, right = (columns.get(role, []) for role in PAIRS[family])
    return (left, right) if left and right else None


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
    if value is None:
        text = {
            "> 0": f"is zero or below zero, or smaller than {_MARGIN}",
            "< 0": f"is zero or above zero, or smaller in size than {_MARGIN}",
            "!= 0": f"is zero, or smaller in size than {_MARGIN}",
            "≈ 0": f"is larger in size than {_MARGIN}",
        }[prediction]
        zone: list[float | None] = {
            "> 0": [None, 0.0],
            "< 0": [0.0, None],
            "!= 0": [0.0, 0.0],
            "≈ 0": [None, None],
        }[prediction]
        return {"text": f"The claim is wrong if {effect} {text}.", "zone": zone, "unit": _AT_DESIGN}
    metric = str(sesoi["metric"])  # type: ignore[index]
    text = {
        "> 0": f"is at or below {value}",
        "< 0": f"is at or above {-value}",
        "!= 0": f"lies between {-value} and {value}",
        "≈ 0": f"lies outside {-value} and {value}",
    }[prediction]
    zone = {
        "> 0": [None, value],
        "< 0": [-value, None],
        "!= 0": [-value, value],
        "≈ 0": [None, None],
    }[prediction]
    out: dict[str, Any] = {
        "text": f"The claim is wrong if {effect} {text} ({metric}).",
        "zone": zone,
        "unit": metric,
    }
    return {**out, "within": [-value, value]} if prediction == "≈ 0" else out
