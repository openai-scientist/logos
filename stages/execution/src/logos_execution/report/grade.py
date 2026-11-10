"""The evidence grade of a verdict: four points, minus one for each weakness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_execution.report.claims import FailedMust

_GRADES = {4: "A", 3: "B", 2: "C"}
_FLAG_REASONS = {
    "not_robust": "not robust: a robustness fork reaches a different verdict",
    "bad_diagnostic": "a model diagnostic is bad",
    "negative_control_associated": "the negative control outcome is associated with the exposure",
    "permutation_disagrees": "the permutation p value and the model p value disagree",
}
#: Flags that lose no point: a declared, planned step, and a comparison that is not the verdict.
_NO_POINT_FLAGS = frozenset({"fallback_used", "adjustment_dependent"})


NOT_FRESH_REASON = (
    "not fresh: earlier runs on this dataset file already saw the result of this claim"
)


def lose_not_fresh_point(found: Mapping[str, Any]) -> dict[str, Any]:
    """``found`` (a grade) with one point less and the reason that earlier runs saw the claim;
    ``found`` itself when it is grade D with no points or already carries that reason."""
    if NOT_FRESH_REASON in found["reasons"] or found["points"] == 0:
        return dict(found)
    points = found["points"] - 1
    return {
        **found,
        "grade": _GRADES.get(points, "D"),
        "points": points,
        "reasons": [*found["reasons"], NOT_FRESH_REASON],
    }


UNCONFIRMED_LABEL_REASON = (
    "unconfirmed timing label: the plan does not confirm that the adjustment variables were "
    "measured before the exposure"
)


def imprecision_reason(estimate: Mapping[str, Any], sesoi: float) -> str | None:
    """The reason that the interval of the main estimate crosses the margin (``-sesoi`` or
    ``sesoi`` lies inside it); None when it does not."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    if not (low < sesoi < high or low < -sesoi < high):
        return None
    return (
        f"imprecise: the interval [{low:.3g}, {high:.3g}] crosses the margin {sesoi:.3g}, so the "
        "data do not settle whether the difference reaches it"
    )


def inconsistency_reason(forks: Sequence[str]) -> str | None:
    """The reason that comparison forks (named in ``forks``) estimate the other sign than the
    planned set; None for no fork."""
    if not forks:
        return None
    return (
        "inconsistent: the comparison set " + ", ".join(forks) + " gives the other sign than the "
        "planned set"
    )


def grade(
    verdict: str,
    flags: Sequence[str],
    observational: bool,
    exploratory: bool,
    limitations: Sequence[str] = (),
    failed_musts: Sequence[FailedMust] = (),
    notes: Sequence[str] = (),
    flag_reasons: Mapping[str, str] | None = None,
    weaknesses: Sequence[str] = (),
) -> dict[str, Any]:
    """The grade, its points and one reason for every point lost. A flag costs a point except
    ``fallback_used``, which is a declared, planned step, and ``adjustment_dependent``, a
    comparison with other adjustment sets that is never the verdict. ``adjustment_flips`` costs a
    point: a comparison set lies outside the planned interval. ``flag_reasons`` gives the reason of
    a flag in place of the standard one. Each recorded limitation (a
    tipping point of the missing-data sensitivity analysis, or an imputation that failed) costs a
    point and its reason is the limitation's own text. Each failed requirement of an earlier stage
    costs a point and its reason is its own line; the grade then lists them under
    ``failed_musts``. A limit of the data that fails no requirement is a note: it costs no point
    and the grade lists it under ``notes``. Each of ``weaknesses`` (imprecision, an unconfirmed
    timing label, a comparison fork with the other sign; the reasons come from the functions
    above) costs a point and is its own reason. A verdict that is not
    computed has no result to rest on and is grade D."""
    if verdict == "not_computed":
        return {
            "grade": "D",
            "points": 0,
            "reasons": ["not computed: there is no result to grade"],
        }
    points = 4
    reasons: list[str] = []
    if observational:
        points -= 1
        reasons.append("observational data: the exposure was not assigned by the researcher")
    if exploratory:
        points -= 1
        reasons.append("exploratory: not a confirmatory test")
    for flag in flags:
        if flag in _NO_POINT_FLAGS:
            continue
        points -= 1
        reasons.append(
            (flag_reasons or {}).get(flag) or _FLAG_REASONS.get(flag, f"flag raised: {flag}")
        )
    for limitation in limitations:
        points -= 1
        reasons.append(f"missing-data sensitivity: {limitation}")
    for must in failed_musts:
        points -= 1
        reasons.append(f"required step not met ({must.kind}, {must.source}): {must.reason}")
    for weakness in weaknesses:
        points -= 1
        reasons.append(weakness)
    points = max(points, 0)
    result: dict[str, Any] = {
        "grade": _GRADES.get(points, "D"),
        "points": points,
        "reasons": reasons,
    }
    if notes:
        result["notes"] = list(notes)
    if failed_musts:
        result["failed_musts"] = [must.as_dict() for must in failed_musts]
    return result
