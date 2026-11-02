"""A credibility rating for a candidate subgroup finding, written by code.

The items and the way they are combined follow the ICEMAN form, version 1.1, an instrument for
effect modification in randomised trials. Here it is applied to a scan of an observational table,
so it is an adaptation: "before randomisation" becomes "before or with the exposure", every
candidate is post hoc, and the stage reads no evidence card text. The rating is a ceiling that the
form's strategy allows. It is printed with the candidate and never changes a verdict or a tier.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_execution.report.judge import p_text

ADAPTATION = (
    "An adaptation of ICEMAN version 1.1, a form for effect modification in randomised trials. "
    "It rates how credible the modification is. It changes no verdict and no tier."
)

DEFINITE = "definitely reduces"
PROBABLE = "probably reduces"
NONE = "does not reduce"
NOT_APPLICABLE = "not applicable"

#: The form does not rate a modification whose interaction p value is above this.
NOT_RATED_ABOVE = 0.1
#: Interaction p value (two-sided) bands of item 3: upper limit, form option, effect.
_BANDS = (
    (0.005, "Chance an unlikely explanation", NONE),
    (0.01, "Chance may not explain", NONE),
    (0.05, "Chance a likely explanation or unclear", PROBABLE),
)
_PRIOR = "Little or no support or unclear"


def _item(rating: str, effect: str, comment: str) -> dict[str, str]:
    return {"rating": rating, "effect": effect, "comment": comment}


def two_sided(p_one_sided: float) -> float:
    """The two-sided p of a test whose one-sided p is given, in the direction tested."""
    return min(1.0, 2 * min(p_one_sided, 1 - p_one_sided))


def ceiling(effects: list[str]) -> str:
    """The highest overall rating the form's strategy allows for the effects of its items: all
    items reduce credibility, very low; two definite, at most low; one definite or two probable,
    at most moderate; none, high. One probable alone is not named by the form; it keeps the
    rating below the high that is given for none."""
    applicable = [e for e in effects if e != NOT_APPLICABLE]
    definite = applicable.count(DEFINITE)
    probable = applicable.count(PROBABLE)
    if definite + probable == len(applicable):
        return "very low"
    if definite >= 2:
        return "low"
    if definite == 1 or probable >= 1:
        return "moderate"
    return "high"


def _timing(timing: str) -> dict[str, str]:
    if timing == "unknown":
        return _item(
            "Unclear",
            PROBABLE,
            "The dictionary does not say whether the modifier was measured before or with the "
            "exposure. The form reads a completely unclear item as probably reduced credibility.",
        )
    when = "before" if timing == "before" else "at the same time as"
    return _item(
        f"Measured {when} the exposure",
        NONE,
        f"The dictionary places the modifier {when} the exposure.",
    )


def _chance(test: Mapping[str, Any]) -> tuple[dict[str, str], float | None]:
    if not test.get("computed"):
        return (
            _item(
                "Chance a likely explanation or unclear",
                PROBABLE,
                "No interaction test could be computed on the held-back rows.",
            ),
            None,
        )
    p = float(f"{two_sided(float(test['p_one_sided'])):.10g}")
    if not test.get("sign_agrees"):
        return (
            _item(
                "Chance a very likely explanation",
                DEFINITE,
                f"The held-back rows show the interaction in the opposite direction to the scan "
                f"(two-sided p {p_text(p)}).",
            ),
            p,
        )
    for upper, option, effect in _BANDS:
        if p <= upper:
            return _item(option, effect, f"The two-sided interaction p value is {p_text(p)}."), p
    return (
        _item(
            "Chance a very likely explanation",
            DEFINITE,
            f"The two-sided interaction p value is {p_text(p)}, above 0.05.",
        ),
        p,
    )


def _number(entry: Mapping[str, Any], test: Mapping[str, Any]) -> dict[str, str]:
    if entry.get("surprise") and entry.get("noise_bar") is not None:
        adjusted = test.get("p_adjusted") is not None
        return _item(
            "Probably yes",
            NONE,
            "The scan was read against a noise bar over every modifier level it tried"
            + (
                " and the candidate's p value is adjusted for the most candidates a run may have."
                if adjusted
                else "."
            )
            + " No protocol fixed the modifiers before the data, so this is not the top option.",
        )
    return _item(
        "Probably no or unclear",
        PROBABLE,
        "The number of modifiers tried is not considered by a noise bar.",
    )


def rate(*, timing: str, test: Mapping[str, Any], entry: Mapping[str, Any]) -> dict[str, Any]:
    """The rating of one candidate: ``timing`` of its modifier (``before``, ``at`` or
    ``unknown``), ``test`` the confirmation test on the held-back rows and ``entry`` the ledger
    entry of the scan that found it."""
    chance, p = _chance(test)
    items = {
        "timing": _timing(timing),
        "direction": _item(
            "Definitely no",
            DEFINITE,
            "The candidate comes from a scan after the unseal: it is post hoc by construction.",
        ),
        "prior_evidence": _item(
            _PRIOR,
            PROBABLE,
            "No prior evidence is counted: the stage reads no evidence card text, so none can "
            "be verified for this modifier.",
        ),
        "chance": chance,
        "number_of_modifiers": _number(entry, test),
        "cut_points": _item(
            "Not applicable",
            NOT_APPLICABLE,
            "Number columns are refused as modifiers, so no cut point is chosen.",
        ),
    }
    record: dict[str, Any] = {"adaptation": ADAPTATION, "interaction_p": p, "items": items}
    if p is not None and p > NOT_RATED_ABOVE:
        return record | {
            "overall": None,
            "note": "Not rated: the form is not applied when the interaction p value "
            f"({p_text(p)}) is above {NOT_RATED_ABOVE}, because it gives very little support to "
            "a modification.",
        }
    return record | {
        "overall": ceiling([i["effect"] for i in items.values()]),
        "note": "The overall rating is the highest the form's strategy allows, driven by the "
        "items that reduce credibility.",
    }
