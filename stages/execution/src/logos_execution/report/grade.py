"""The evidence grade of a verdict: four points, minus one for each weakness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_GRADES = {4: "A", 3: "B", 2: "C"}
_FLAG_REASONS = {
    "not_robust": "not robust: a robustness fork reaches a different verdict",
    "bad_diagnostic": "a model diagnostic is bad",
    "negative_control_associated": "the negative control outcome is associated with the exposure",
    "permutation_disagrees": "the permutation p value and the model p value disagree",
}


def grade(
    verdict: str,
    flags: Sequence[str],
    observational: bool,
    exploratory: bool,
    limitations: Sequence[str] = (),
) -> dict[str, Any]:
    """The grade, its points and one reason for every point lost. A flag costs a point except
    ``fallback_used``, which is a declared, planned step. Each recorded limitation (a tipping
    point of the missing-data sensitivity analysis, or an imputation that failed) costs a point
    and its reason is the limitation's own text. A verdict that is not computed has no result to
    rest on and is grade D."""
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
        if flag == "fallback_used":
            continue
        points -= 1
        reasons.append(_FLAG_REASONS.get(flag, f"flag raised: {flag}"))
    for limitation in limitations:
        points -= 1
        reasons.append(f"missing-data sensitivity: {limitation}")
    points = max(points, 0)
    return {"grade": _GRADES.get(points, "D"), "points": points, "reasons": reasons}
