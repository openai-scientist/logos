"""What would show a hypothesis wrong, and the smallest effect that would matter: both computed by
code from the prediction, the dataset columns and the published range of the cards it cites. No
model writes them."""

from __future__ import annotations

from typing import Any

#: The conventional small effect of each measure a published range can set a threshold on. A
#: published effect is what others found, not the least that matters, so it may only tighten this
#: margin: a large published effect would otherwise call a real smaller one negligible.
_SMALL = {"correlation": 0.1, "standardized mean difference": 0.2}
_AT_DESIGN = "the unit of the effect set at design"
_MARGIN = "the smallest effect of interest, which the design stage sets"


def sesoi_suggestion(found: dict[str, Any] | None) -> dict[str, Any]:
    """The smallest effect of interest a published range suggests: the smallest size it holds, at
    most the conventional small effect of its measure. When the range gives none, ``value`` is None
    and ``limitation`` says why in plain words."""
    if found is None:
        return {
            "value": None,
            "limitation": "no cited card reports a comparable effect that supports this claim",
        }
    measure, low, high = found["measure"], found["low"], found["high"]
    label = {k: found[k] for k in ("indirect", "indirect_card_ids") if k in found}
    return {**_suggest(found, measure, low, high), **label}


def _suggest(found: dict[str, Any], measure: str, low: float, high: float) -> dict[str, Any]:
    if (small := _SMALL.get(measure)) is None:
        return {
            "value": None,
            "limitation": f"the published {measure} is a ratio, which has no size around zero",
        }
    if low * high <= 0:
        return {
            "value": None,
            "limitation": "the published effects disagree in sign or touch zero",
        }
    return {
        "value": float(f"{min(abs(low), abs(high), small):.4g}"),
        "metric": measure,
        "source": "the smallest published effect, at most the conventional small effect",
        "card_ids": found["card_ids"],
    }


def falsification(
    prediction: str,
    exposure: list[str],
    outcome: list[str],
    sesoi: dict[str, Any] | None = None,
    causal: bool = False,
) -> dict[str, Any]:
    """The result that would show the claim wrong: the text, the zone of the effect (a None end is
    open) and its unit. The threshold is the suggested smallest effect of interest; without one the
    zone stops at zero and the text names the margin the design stage sets. A claim of no effect
    has no single zone, so its bounds are in ``within``. Only a causal claim names an effect; any
    other names the association, so the words claim no more than the claim type."""
    effect = (
        f"the effect of {', '.join(exposure)} on {', '.join(outcome)}"
        if causal
        else f"the association of {', '.join(exposure)} with {', '.join(outcome)}"
    )
    threshold = sesoi or {}
    value = threshold.get("value")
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
    metric = str(threshold["metric"])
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
    made = f"The claim is wrong if {effect} {text} ({metric})."
    result: dict[str, Any] = {"text": made, "zone": zone, "unit": metric}
    return {**result, "within": [-value, value]} if prediction == "≈ 0" else result
