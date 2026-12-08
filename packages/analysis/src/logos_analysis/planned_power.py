"""The power the plan computed at the smallest effect of interest, and what a significant estimate
from a test with that power would overstate (the type M error of Gelman and Carlin, 2014). Both are
facts for the reading of a claim: they cap nothing and correct no estimate."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from scipy.stats import norm

_SAME_POINT = 1e-3


def _terms(shift: float, cut: float, two_sided: bool) -> tuple[float, float]:
    """The probability that a standard normal estimate centred at ``shift`` is significant at the
    cut (in the direction of the effect, or in either), and the integral of ``|x|`` over it."""
    mass = float(norm.sf(cut - shift))
    weighted = shift * mass + float(norm.pdf(cut - shift))
    if two_sided:
        low = float(norm.cdf(-cut - shift))
        mass += low
        weighted += -shift * low + float(norm.pdf(cut + shift))
    return mass, weighted


def type_m_ratio(
    power: float, alpha: float = 0.05, df: float | None = None, two_sided: bool = True
) -> float | None:
    """The expected ``|estimate| / |true effect|`` among the significant results of a test of level
    ``alpha`` whose power at the true effect is ``power`` (Gelman and Carlin, 2014). The estimate
    is normal around the true effect, scaled to a standard error of one, so the effect is the
    ``shift`` that gives ``power``. With ``df`` the test is the t test (the F test of one slope) on
    that many residual degrees of freedom: the standard error is estimated, so the cut is
    ``t_crit * sqrt(V / df)`` for a chi-square ``V``, and the ratio integrates over ``V``. Without
    it the test is the normal one and the ratio has a closed form. ``two_sided=False`` counts only
    significant estimates in the direction of the effect. None when ``power`` is not above
    ``alpha``, where a significant result says nothing of the size."""
    from scipy.integrate import quad
    from scipy.stats import chi2, nct, t

    if not (alpha < power < 1) or not 0 < alpha < 1:
        return None
    tail = alpha / 2 if two_sided else alpha
    if df is None:
        cut = float(norm.isf(tail))

        def reach(shift: float) -> float:
            return _terms(shift, cut, two_sided)[0]

    else:
        crit = float(t.isf(tail, df))

        def reach(shift: float) -> float:
            high = float(nct.sf(crit, df, shift))
            return high + (float(nct.cdf(-crit, df, shift)) if two_sided else 0.0)

    low, high = 0.0, 60.0
    for _ in range(200):
        mid = (low + high) / 2
        got = reach(mid)
        # the non-central t is undefined far out, where the power is one
        if (got if got == got else 1.0) < power:
            low = mid
        else:
            high = mid
    shift = (low + high) / 2
    if df is None:
        mass, weighted = _terms(shift, cut, two_sided)
    else:
        lo, hi = float(chi2.ppf(1e-13, df)), float(chi2.isf(1e-13, df))

        def part(v: float, which: int) -> float:
            cut = crit * math.sqrt(v / df)
            return float(chi2.pdf(v, df)) * _terms(shift, cut, two_sided)[which]

        mass = quad(part, lo, hi, args=(0,), epsabs=1e-12, epsrel=1e-9, limit=400)[0]
        weighted = quad(part, lo, hi, args=(1,), epsabs=1e-12, epsrel=1e-9, limit=400)[0]
    return weighted / (mass * shift)


def _number(value: Any) -> float | None:
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else None


def planned_power(hypothesis: Mapping[str, Any]) -> dict[str, Any] | None:
    """The planned power of ``hypothesis`` at its smallest effect of interest, from the plan's
    ``decision_rule.power_curve``: ``kind`` is ``at_sesoi`` with the one point of the stated SESOI,
    or ``candidates`` with every point that has a power (the SESOI is not stated, or the curve
    holds no point at it, and ``sesoi`` then names the stated value). Each point carries its
    ``type_m``. The curve's assumptions travel with it. None when the plan computed no power."""
    rule = hypothesis.get("decision_rule")
    curve = rule.get("power_curve") if isinstance(rule, Mapping) else None
    if not isinstance(curve, Mapping):
        return None
    alpha = _number(curve.get("alpha")) or 0.05
    df = _number(curve.get("df_den"))
    two_sided = curve.get("sided", "two") != "one"
    # a curve that stores no test is read as the normal two-sided one, and says so
    basis = (
        f"t test on {df:g} residual degrees of freedom, {'two' if two_sided else 'one'}-sided"
        if df is not None
        else "normal approximation, two-sided"
        if "sided" not in curve
        else f"normal approximation, {'two' if two_sided else 'one'}-sided"
    )
    points = []
    for point in curve.get("points") or []:
        power, value = _number(point.get("power")), _number(point.get("value"))
        if power is None or value is None:
            continue
        points.append(
            {
                "id": point.get("id"),
                "value": value,
                "power": power,
                "type_m": type_m_ratio(power, alpha, df, two_sided),
            }
        )
    if not points:
        return None
    stated = _number(rule.get("sesoi"))
    chosen = [p for p in points if stated and math.isclose(p["value"], stated, rel_tol=_SAME_POINT)]
    return {
        "kind": "at_sesoi" if chosen else "candidates",
        "sesoi": stated,
        "points": chosen[:1] or points,
        "alpha": alpha,
        "type_m_basis": basis,
        "n": curve.get("n"),
        "assumptions": curve.get("assumptions"),
    }


def planned_power_words(found: Mapping[str, Any] | None) -> str:
    """The plain sentence for ``planned_power``'s result: the power at each point and how far a
    significant estimate would overstate a true effect of that size."""
    if not found:
        return ""
    parts = []
    for p in found["points"]:
        said = f"planned power {p['power']:.2f} at an effect of {p['value']:g}"
        if p["type_m"] is not None:
            said += (
                f", where a significant estimate would exaggerate it by about {p['type_m']:.1f}x"
            )
        parts.append(said)
    if found["kind"] == "at_sesoi":
        lead = "at the stated smallest effect of interest: "
    elif found.get("sesoi"):
        lead = (
            f"the plan computed no power at the stated smallest effect of interest "
            f"({found['sesoi']:g}); at the candidate effects: "
        )
    else:
        lead = "at the candidate smallest effects of interest (none is stated): "
    basis = found.get("type_m_basis")
    return lead + "; ".join(parts) + (f" (exaggeration: {basis})" if basis else "")
