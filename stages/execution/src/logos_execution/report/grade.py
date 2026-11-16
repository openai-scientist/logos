"""The evidence grade of a verdict: four points, minus one for each weakness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

from logos_execution.report.claims import FailedMust
from logos_execution.report.flags import FLAGS

_GRADES = {4: "A", 3: "B", 2: "C"}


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
    "measured before the exposure, and adding the unconfirmed columns changes the verdict"
)
#: The same label when no fork shows a different verdict: an assumption, a note on the grade.
UNCONFIRMED_LABEL_NOTE = (
    "unconfirmed timing label: the plan does not confirm that the adjustment variables were "
    "measured before the exposure; no comparison fork reaches another verdict"
)


ROBUST = "robust"
FRAGILE = "fragile"
NOT_ASSESSED = "not_assessed"
#: The claim whose grade an identification that is fragile lowers; an unmeasured confounder does
#: not make an association false, and a prediction has no exposure to confound.
_IDENTIFIED_CLAIM = "causal"


def _not_assessed(reason: str) -> dict[str, Any]:
    return {"status": NOT_ASSESSED, "reason": f"not assessed: {reason}"}


def identification(block: Mapping[str, Any] | None) -> dict[str, Any]:
    """Whether an unmeasured confounder as strong as the strongest measured covariate could
    remove the main effect, read from the sensitivity block of the verdict.

    Cinelli and Hazlett (2020): a confounder whose partial R2 with the exposure and with the
    outcome are both below the robustness value RV_q,alpha (q = 1) cannot bring the estimate to
    insignificance at alpha. The benchmark is each measured covariate's bound (kd = ky = 1); the
    strongest is the one with the largest of its two partial R2. ``robust`` when the robustness
    value is larger than that bound, ``fragile`` when it is not, ``not_assessed`` when the block
    gives no robustness value, no covariate bound, or an interval that already holds zero."""
    if not block or block.get("status") != "computed":
        return _not_assessed("the sensitivity block of the result was not computed")
    robustness = block.get("robustness") or {}
    if robustness.get("status") != "computed":
        reason = robustness.get("reason") or "no robustness value was recorded"
        return _not_assessed(f"the robustness value was not computed ({reason})")
    rv = robustness["rv_qa"]
    if not rv > 0:
        return _not_assessed(
            "the interval of the least-squares fit already holds zero, so there is no estimate for "
            "a confounder to explain away"
        )
    bounds = [b for b in robustness.get("bounds") or [] if "gap" not in b]
    if not bounds:
        return _not_assessed("no measured covariate gives a benchmark bound")
    strongest = max(bounds, key=lambda b: max(b["r2dz_x"], b["r2yz_dx"]))
    bound = max(strongest["r2dz_x"], strongest["r2yz_dx"])
    name = strongest["covariate"]
    numbers = (
        f"the robustness value {rv:.3g} against the partial R2 bound {bound:.3g} of {name} "
        f"(exposure {strongest['r2dz_x']:.3g}, outcome {strongest['r2yz_dx']:.3g})"
    )
    if rv > bound:
        status = ROBUST
        reason = (
            f"robust: an unmeasured confounder as strong as {name}, the strongest measured "
            f"covariate, could not explain the estimate away; {numbers}"
        )
    else:
        status = FRAGILE
        reason = (
            f"fragile: an unmeasured confounder as strong as {name}, the strongest measured "
            f"covariate, could explain the estimate away; {numbers}"
        )
    return {
        "status": status,
        "reason": reason,
        "covariate": name,
        "robustness_value": rv,
        "benchmark_r2": bound,
    }


def identification_reason(found: Mapping[str, Any] | None, claim_type: str) -> str | None:
    """The reason of the grade point that a causal claim with a fragile identification loses;
    None for any other claim or identification."""
    if claim_type != _IDENTIFIED_CLAIM or not found or found.get("status") != FRAGILE:
        return None
    return (
        f"fragile identification: an unmeasured confounder as strong as {found['covariate']} "
        f"could remove the effect (robustness value {found['robustness_value']:.3g}, not larger "
        f"than the partial R2 bound {found['benchmark_r2']:.3g} of {found['covariate']})"
    )


def imprecision_reason(estimate: Mapping[str, Any], sesoi: float) -> str | None:
    """The reason that the interval of the main estimate crosses the margin (``-sesoi`` or
    ``sesoi`` lies inside it); None when it does not."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    if not (low < sesoi < high or low < -sesoi < high):
        return None
    return (
        f"imprecise: the {CI_LEVEL:.0%} interval [{low:.3g}, {high:.3g}] crosses the margin "
        f"{sesoi:.3g}, so the data do not settle whether the difference reaches it"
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


def second_path_reason(result: Mapping[str, Any] | None) -> str | None:
    """The reason of the grade point that a main result loses when its second computation gave
    another number than the first; None for a result whose two paths agree or whose second path
    did not run (that is a gap in the bundle, not a weakness of the result)."""
    found = (result or {}).get("second_path") or {}
    if found.get("status") != "differs":
        return None
    return (
        "the two computations differ: the estimate was computed a second time from the raw file "
        f"by a separate implementation and {found.get('reason') or 'the numbers differ'}"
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
    """The grade, its points and one reason for every point lost. A flag costs the points of its
    row in ``FLAGS`` (``fallback_used`` and ``adjustment_dependent`` cost none); a flag the table
    does not hold costs a point. ``flag_reasons`` gives the reason of
    a flag in place of the standard one. Each recorded limitation (a
    tipping point of the missing-data sensitivity analysis, or an imputation that failed) costs a
    point and its reason is the limitation's own text. Each failed requirement of an earlier stage
    costs a point and its reason is its own line; the grade then lists them under
    ``failed_musts``. A limit of the data that fails no requirement is a note: it costs no point
    and the grade lists it under ``notes``. Each of ``weaknesses`` (imprecision, an unconfirmed
    timing label whose fork reaches another verdict, a comparison fork with the other sign, a
    fragile identification of a causal claim; the reasons come from the functions above) costs a
    point and is its own reason. A verdict that is
    not computed has no result to rest on and is grade D."""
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
        entry = FLAGS.get(flag)
        if entry is not None and entry.points == 0:
            continue
        points -= entry.points if entry is not None else 1
        standard = entry.reason if entry is not None and entry.reason else f"flag raised: {flag}"
        reasons.append((flag_reasons or {}).get(flag) or standard)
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
