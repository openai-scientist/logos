"""Step 6: what a design can detect before it runs (MIDA diagnosands, Blair et al. 2019).

Two sources, neither reads the relation the design tests:

- ``analytic``: a comparison of groups or a description, from counts and spreads alone (the
  ``Aggregates`` of ``fill``); the standard error of the main estimate is the expected half-width
  of the 95% interval divided by z.
- ``twin_folds``: a comparison of models, from the metric of every fold of one repeat run on a
  twin of the data (the outcome shuffled). The spread of the difference across folds is the noise
  of the comparison when there is no signal; the variance of the mean over the planned folds is
  corrected for overlapping training sets (Nadeau & Bengio 2003).

Power uses the normal approximation, two-sided, at the alpha the multiplicity leaves for one
comparison (Bonferroni bound, the worst case of Holm)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist, stdev
from typing import Any

from logos_design.model import Diagnosis, PowerPoint

_N = NormalDist()
NOT_APPLICABLE = "This question estimates no difference with a rule, so there is no power to check."


def _alpha(alpha: float, comparisons: int, multiplicity: str) -> float:
    if comparisons > 1 and multiplicity not in ("none", "none_needed"):
        return alpha / comparisons
    return alpha


def power(margin: float, se: float, alpha: float) -> float:
    """Two-sided power to find a true difference of ``margin`` with this standard error."""
    if se <= 0:
        return 1.0 if margin != 0 else alpha
    z = _N.inv_cdf(1 - alpha / 2)
    shift = abs(margin) / se
    return _N.cdf(shift - z) + _N.cdf(-shift - z)


def meaningful(margin: float, se: float, alpha: float, sesoi: float) -> float:
    """The chance the interval lies wholly beyond ``sesoi`` (the rule's 'meaningful')."""
    z = _N.inv_cdf(1 - alpha / 2)
    if se <= 0:
        return 1.0 if margin > sesoi else 0.0
    return 1 - _N.cdf((sesoi + z * se - margin) / se)


def equivalent(margin: float, se: float, alpha: float, sesoi: float) -> float:
    """The chance the interval lies wholly within ±``sesoi`` (the rule's 'equivalent')."""
    z = _N.inv_cdf(1 - alpha / 2)
    if se <= 0:
        return 1.0 if abs(margin) < sesoi else 0.0
    if sesoi <= z * se:
        return 0.0
    return _N.cdf((sesoi - z * se - margin) / se) - _N.cdf((-sesoi + z * se - margin) / se)


def detectable(se: float, alpha: float, target: float) -> float:
    """The smallest true difference found with power ``target``."""
    return (_N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(target)) * se


def _built(
    method: str,
    se: float,
    alpha: float,
    target: float,
    sesoi: float | None,
    margins: Sequence[float],
    inputs: dict[str, Any],
    note: str,
) -> Diagnosis:
    smallest = detectable(se, alpha, target)
    anchor = sesoi if sesoi is not None else smallest
    curve = [
        PowerPoint(
            margin=round(anchor * m, 6),
            power=round(power(anchor * m, se, alpha), 4),
            meaningful=None
            if sesoi is None
            else round(meaningful(anchor * m, se, alpha, sesoi), 4),
            equivalent=None
            if sesoi is None
            else round(equivalent(anchor * m, se, alpha, sesoi), 4),
        )
        for m in (0.0, *margins)
    ]
    at = None if sesoi is None else round(power(sesoi, se, alpha), 4)
    return Diagnosis(
        method=method,  # type: ignore[arg-type]
        alpha=round(alpha, 6),
        se=round(se, 6),
        detectable=round(smallest, 6),
        power_at_sesoi=at,
        equivalence_at_zero=None if sesoi is None else round(equivalent(0.0, se, alpha, sesoi), 4),
        adequate=None if at is None else at >= target,
        curve=curve,
        inputs=inputs,
        note=note,
    )


def analytic(
    half_width: float,
    *,
    z: float,
    sesoi: float | None,
    alpha: float,
    target: float,
    margins: Sequence[float],
    comparisons: int,
    multiplicity: str,
    inputs: dict[str, Any],
) -> Diagnosis:
    a = _alpha(alpha, comparisons, multiplicity)
    se = half_width / z
    note = (
        "From the group sizes (counted on the rows the analysis reads) and the spread of the "
        "outcome alone, for a normal-approximation interval like the estimator's; the relation is "
        "not read. "
        + (
            "Without a smallest difference that matters the curve is drawn around the smallest "
            "detectable effect."
            if sesoi is None
            else ""
        )
    ).strip()
    return _built("analytic", se, a, target, sesoi, margins, inputs, note)


def fold_differences(
    folds: Mapping[str, Sequence[Mapping[str, Any]] | None],
    baseline: str,
    compared: Sequence[str],
    metric: str,
) -> dict[str, list[float]]:
    """The difference compared − baseline of ``metric``, fold by fold, for each compared
    configuration that has it on at least two folds."""
    base = {
        (f["repeat"], f["fold"]): f.get(metric)
        for f in (folds.get(baseline) or [])
        if f.get(metric) is not None
    }
    found: dict[str, list[float]] = {}
    for config in compared:
        diffs = [
            float(f[metric]) - float(base[(f["repeat"], f["fold"])])
            for f in (folds.get(config) or [])
            if f.get(metric) is not None and (f["repeat"], f["fold"]) in base
        ]
        if len(diffs) >= 2:
            found[config] = diffs
    return found


def from_twin(
    differences: Mapping[str, Sequence[float]],
    *,
    folds: int,
    repeats: int,
    sesoi: float | None,
    alpha: float,
    target: float,
    margins: Sequence[float],
    comparisons: int,
    multiplicity: str,
    inflation: float = 1.0,
) -> Diagnosis | None:
    """The diagnosis of a comparison of models from the twin's fold differences: the noisiest
    comparison decides (the design must detect the effect on each). With ``inflation`` above 1 the
    curve is also drawn with the spread a real signal may bring (the twin's times ``inflation``):
    power is a band, and the design is adequate only when its lower edge reaches the target."""
    if not differences or folds < 2:
        return None
    spreads = {c: stdev(d) for c, d in differences.items()}
    worst = max(spreads, key=lambda c: spreads[c])
    j = max(1, folds * max(1, repeats))
    se = spreads[worst] * math.sqrt(1 / j + 1 / (folds - 1))
    a = _alpha(alpha, comparisons, multiplicity)
    note = (
        f"From {len(differences[worst])} folds of a twin of the data (the outcome shuffled, so no "
        f"result is seen): the spread of the difference for {worst}, the noisiest comparison, "
        f"corrected for overlapping training sets over the planned {j} folds. With a real signal "
        "the spread is often larger, so read the detectable effect as a lower bound."
    )
    inputs = {
        "spread": {c: round(s, 6) for c, s in spreads.items()},
        "folds_read": len(differences[worst]),
        "planned_folds": j,
        "noisiest": worst,
    }
    found = _built("twin_folds", se, a, target, sesoi, margins, inputs, note)
    if inflation <= 1:
        return found
    wide = se * inflation
    band = [
        PowerPoint(
            margin=c.margin,
            power=round(power(c.margin, wide, a), 4),
            meaningful=None if sesoi is None else round(meaningful(c.margin, wide, a, sesoi), 4),
            equivalent=None if sesoi is None else round(equivalent(c.margin, wide, a, sesoi), 4),
        )
        for c in found.curve
    ]
    low_at = None if sesoi is None else round(power(sesoi, wide, a), 4)
    return found.model_copy(
        update={
            "band": band,
            "power_at_sesoi_low": low_at,
            "detectable_high": round(detectable(wide, a, target), 6),
            "inflation": inflation,
            "adequate": None if low_at is None else low_at >= target,
            "note": note
            + f" The band assumes a real signal may spread the differences up to {inflation:g} "
            "times more; the design is adequate only when the lower edge reaches the target.",
        }
    )


def pending(alpha: float) -> Diagnosis:
    """Not run yet, at the level it will be read at."""
    return Diagnosis(
        method="pending",
        alpha=alpha,
        note="Run the diagnosis: the platform runs one repeat of the folds on a twin of the data "
        "(the outcome shuffled) and reads the noise of the comparison.",
    )


def not_applicable() -> Diagnosis:
    return Diagnosis(method="not_applicable", note=NOT_APPLICABLE)
