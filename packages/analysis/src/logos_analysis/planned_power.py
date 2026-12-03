"""The power the plan computed at the smallest effect of interest, and what a significant estimate
from a test with that power would overstate (the type M error of Gelman and Carlin, 2014). Both are
facts for the reading of a claim: they cap nothing and correct no estimate."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from scipy.stats import norm

_SAME_POINT = 1e-3


def type_m_ratio(power: float, alpha: float = 0.05) -> float | None:
    """The expected ``|estimate| / |true effect|`` among the significant results of a two-sided
    z test of level ``alpha`` whose power at the true effect is ``power``. The estimate is normal
    around the true effect (taken as 1, so its standard error is ``1 / shift``); ``shift`` is the
    root of ``power = Phi(shift - z) + Phi(-shift - z)``, ``z = z_{1 - alpha/2}``. The ratio is the
    closed form of ``E[|X| ; |X| > z se] / (power * effect)``. None when ``power`` is not above
    ``alpha``, where a significant result says nothing of the size."""
    if not (alpha < power < 1) or not 0 < alpha < 1:
        return None
    z = float(norm.isf(alpha / 2))
    low, high = 0.0, z + float(norm.isf(1e-15))
    for _ in range(200):
        mid = (low + high) / 2
        if float(norm.cdf(mid - z) + norm.cdf(-mid - z)) < power:
            low = mid
        else:
            high = mid
    shift = (low + high) / 2
    upper = shift * float(norm.sf(z - shift)) + float(norm.pdf(z - shift))
    lower = -shift * float(norm.cdf(-z - shift)) + float(norm.pdf(z + shift))
    return (upper + lower) / (power * shift)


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
                "type_m": type_m_ratio(power, alpha),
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
    lead = (
        "at the stated smallest effect of interest: "
        if found["kind"] == "at_sesoi"
        else ("at the candidate smallest effects of interest (none is stated): ")
    )
    return lead + "; ".join(parts)
