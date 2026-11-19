"""Minimum detectable effects for a fixed sample, the planning question of secondary data.

``mde_two_groups`` solves the standardized difference d that a two-sample pooled t test detects
with the target power at the given group sizes (noncentral t, as ``independent_pooled_t`` does
for the sample size). ``power_two_groups`` gives the power of that test at a raw effect and a
standard deviation for the given group sizes. ``correlation_mde`` solves the smallest |r| a test of
zero correlation detects, by the Fisher z approximation of ``logos_analysis.detectable``, which the
hypothesis stage uses too. None assesses whether the plan is valid.
"""

import hashlib
import json
import math

from logos_analysis.detectable import correlation_mde

from logos_experiment_design.science.models import CalculationRequest, CalculationResult

_METHODS = ("mde_two_groups", "power_two_groups", "correlation_mde")


def _checked(request: CalculationRequest, result: CalculationResult) -> bool:
    reasons = result.reasons
    if request.alpha is None or not 0 < request.alpha < 1:
        reasons.append("alpha must be between 0 and 1")
    if request.sidedness not in {"one_sided", "two_sided"}:
        reasons.append("sidedness unsupported")
    if request.calculator_id != "power_two_groups" and (
        request.target_power is None or not 0 < request.target_power < 1
    ):
        reasons.append("target power must be between zero and one")
    if request.calculator_id == "power_two_groups":
        for name in ("effect", "sd"):
            quantity = getattr(request, name)
            if quantity is None or quantity.value is None or not quantity.value > 0:
                reasons.append(f"{name} must be above zero")
    if request.calculator_id in {"mde_two_groups", "power_two_groups"}:
        groups = request.n_groups
        if groups is None or len(groups) != 2 or any(n < 2 for n in groups):
            reasons.append("n_groups needs the two group sizes, each at least 2")
    elif request.n_total is None or request.n_total < 4:
        reasons.append("n_total must be at least 4")
    return not reasons


def _pooled_t_power(d: float, n1: int, n2: int, alpha: float, two_sided: bool) -> float:
    """The power of the pooled two-sample t test at the standardized difference ``d``."""
    from scipy.stats import nct, t  # lazy: scipy dominates import time

    df = n1 + n2 - 2
    critical = float(t.isf(alpha / (2 if two_sided else 1), df))
    nc = d / math.sqrt(1 / n1 + 1 / n2)
    # scipy returns nan at a very large noncentrality: the upper tail is then 1, the lower 0
    upper = nct.sf(critical, df, nc)
    lower = nct.cdf(-critical, df, nc) if two_sided else 0.0
    return float((1.0 if math.isnan(upper) else upper) + (0.0 if math.isnan(lower) else lower))


def _two_groups(request: CalculationRequest, result: CalculationResult) -> None:
    from scipy.optimize import brentq  # lazy: scipy dominates import time

    n1, n2 = request.n_groups
    two_sided = request.sidedness == "two_sided"

    def power(d: float) -> float:
        return _pooled_t_power(d, n1, n2, request.alpha, two_sided)

    if power(0.0) >= request.target_power:
        result.reasons.append("target power must exceed alpha")
        return
    high = 1.0
    while power(high) < request.target_power:
        high *= 2
        if high > 1e6:
            result.reasons.append("target power is unattainable at the stated sample")
            return
    result.mde = float(brentq(lambda d: power(d) - request.target_power, 0.0, high, xtol=1e-10))
    result.df = n1 + n2 - 2
    result.normalized_inputs = {"n1": float(n1), "n2": float(n2), "alpha": request.alpha}
    result.assumptions = [
        "Normal outcomes; common variance; two independent groups of the stated sizes",
        "The result is the minimum detectable standardized difference (Cohen's d)",
    ]
    result.applicability = ["Supported pooled t planning model under declared assumptions"]


def _power(request: CalculationRequest, result: CalculationResult) -> None:
    n1, n2 = request.n_groups
    effect, sd = request.effect.value, request.sd.value
    result.power = _pooled_t_power(
        effect / sd, n1, n2, request.alpha, request.sidedness == "two_sided"
    )
    result.df = n1 + n2 - 2
    result.normalized_inputs = {
        "n1": float(n1),
        "n2": float(n2),
        "alpha": request.alpha,
        "effect": effect,
        "sd": sd,
    }
    result.assumptions = [
        "Normal outcomes; common variance; two independent groups of the stated sizes",
        "The result is the power of the pooled two-sample t test at the stated raw effect",
    ]
    result.applicability = ["Supported pooled t planning model under declared assumptions"]


def _correlation(request: CalculationRequest, result: CalculationResult) -> None:
    n = request.n_total
    mde = correlation_mde(n, request.alpha, request.target_power, request.sidedness == "two_sided")
    if mde is None:
        result.reasons.append("target power must exceed alpha")
        return
    result.mde = mde
    result.implementation = "fisher-z-approximation"
    result.normalized_inputs = {"n_total": float(n), "alpha": request.alpha}
    result.assumptions = [
        "Bivariate normal variables; independent observations",
        "Fisher z approximation: the result is the minimum detectable |r|",
    ]
    result.applicability = ["Fisher z planning approximation under declared assumptions"]


def calculate(request: CalculationRequest) -> CalculationResult:
    raw = json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode()).hexdigest()
    method = request.calculator_id or "unsupported"
    result = CalculationResult(
        id="calc:" + digest,
        request_hash=digest,
        method_id=method,
        implementation="scipy-noncentral-t",
        status="not_computed",
    )
    if method not in _METHODS:
        result.implementation = "unavailable"
        result.reasons.append("calculator_id is missing or unsupported")
        return result
    if not _checked(request, result):
        result.applicability = list(result.reasons)
        return result
    {"mde_two_groups": _two_groups, "power_two_groups": _power, "correlation_mde": _correlation}[
        method
    ](request, result)
    if result.reasons:
        result.applicability = list(result.reasons)
        return result
    result.status = "computed"
    return result
