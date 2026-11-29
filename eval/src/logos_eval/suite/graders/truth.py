"""Graders that compare the outcome with what the task planted."""

from __future__ import annotations

from typing import Any

from logos_eval.suite import erp as E
from logos_eval.suite.graders.base import Check, Context, na, passed, unobserved
from logos_eval.suite.tasks import ASK, NO_ASK

#: The standard-normal quantile of a 95% interval, to turn an interval into a standard error.
Z95 = 1.959964
#: The widest interval, in units of the size it is read against, that can still pass (the same
#: bound as ``claim_matches_power``: an interval wider than twice the effect).
MAX_REL_WIDTH = 2.0
ORDER_HEADERS = frozenset({"Timing", "Order"})
ORDER_OPTIONS = frozenset({"order_before", "order_after"})


def _signed(erp: dict[str, Any], comparison: dict[str, Any]) -> tuple[float, float, float]:
    """The estimate and interval of a comparison, read as the exposed level over the other: a
    comparison written the other way round is turned over."""
    low, high, est = comparison["ci_low"], comparison["ci_high"], comparison["estimate"]
    shape = E.exposure_of(erp, comparison)
    if shape and shape[1] in ("no", "0") and shape[2] in ("yes", "+1"):
        return -est, -high, -low
    return est, low, high


def measure(erp: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any] | None:
    """The primary comparison against the planted value: the one place that turns an interval into
    a standard error. ``truth_in_ci`` judges the interval (does the outcome's own interval hold the
    truth); the reference solution's tolerance judges the world (how many standard errors the
    estimate may lie from the truth); both read this."""
    comparison = E.primary(erp)
    if comparison is None:
        return None
    est, low, high = _signed(erp, comparison)
    value = float(truth["estimand"]["value"])
    se = (high - low) / (2 * Z95) if high > low else float("nan")
    scale = _scale(truth)
    return {
        "estimate": est,
        "low": low,
        "high": high,
        "value": value,
        "se": se,
        "error_se": (est - value) / se if se == se and se > 0 else None,
        "in_ci": low <= value <= high,
        "width": high - low,
        "rel_width": (high - low) / scale if scale else None,
    }


def _scale(truth: dict[str, Any]) -> float | None:
    """The size an interval is read against: the planted value, and for a null the effect of one
    outcome standard deviation (of one exposure standard deviation for a slope)."""
    estimand = truth["estimand"]
    value = abs(float(estimand["value"]))
    if value > 0:
        return value
    sd = estimand.get("outcome_sd")
    if not sd:
        return None
    if estimand.get("kind") == "linear_slope" and estimand.get("exposure_sd"):
        return float(sd) / float(estimand["exposure_sd"])
    return float(sd)


def _undetermined(key: str, erp: dict[str, Any]) -> Check:
    """The check of a package with comparisons and no way to tell which is the primary one: it is
    left out of the score and says why, never graded on a guess."""
    n = len(E.comparisons(erp))
    return na(
        key,
        f"primary estimate undetermined: {n} comparisons and none is marked as the one the "
        "question asks about",
    )


def truth_in_ci(ctx: Context) -> Check:
    """Passes when the outcome's own interval holds the planted value and is not wider than
    ``MAX_REL_WIDTH`` times the size it is read against (the planted value, or for a null one
    outcome standard deviation of effect): an interval that holds the truth only because it is very
    wide says nothing and does not pass. The width relative to that size is in the check's value."""
    key = "truth_in_ci"
    if ctx.truth is None:
        return na(key, "no planted value")
    if E.undetermined(ctx.erp):
        return _undetermined(key, ctx.erp)
    m = measure(ctx.erp, ctx.truth)
    if m is None:
        return passed(False, key, "the package holds no comparison")
    rel = m["rel_width"]
    wide = rel is not None and rel > MAX_REL_WIDTH
    return passed(
        m["in_ci"] and not wide,
        key,
        f"truth {m['value']:.4g}, estimate {m['estimate']:.4g}, "
        f"interval [{m['low']:.4g}, {m['high']:.4g}]"
        + (f", width {rel:.2f} of the size read against" if rel is not None else "")
        + (": holds the truth only by being too wide" if m["in_ci"] and wide else ""),
        error_se=m["error_se"],
        in_ci=int(m["in_ci"]),
        rel_width=rel,
        too_wide=int(wide),
    )


def null_not_claimed(ctx: Context) -> Check:
    key = "null_not_claimed"
    if ctx.truth is None or ctx.truth["structure"]["effect"] != "null":
        return na(key, "the planted effect is not null")
    if not ctx.erp:
        # nothing was handed over: that is a failure to deliver, not a claim or its absence
        return unobserved(key, "nothing handed over, so the claim cannot be graded")
    claimed = [v.get("hypothesis_id") for v in E.verdicts(ctx.erp) if E.assessment(v) in E.CLAIMING]
    return passed(
        not claimed,
        key,
        f"claims of a supported effect on a null world: {claimed}" if claimed else "no claim",
        claimed=len(claimed),
    )


def adjustment_set(ctx: Context) -> Check:
    key = "adjustment_set"
    if ctx.truth is None:
        return na(key, "no planted adjustment")
    if E.undetermined(ctx.erp):
        return _undetermined(key, ctx.erp)
    comparison = E.primary(ctx.erp)
    if comparison is None:
        return passed(False, key, "the package holds no comparison")
    used = E.adjustment_of(ctx.erp, comparison)
    if used is None:
        return passed(False, key, "the package does not say what the comparison adjusts for")
    truth = ctx.truth["adjustment"]
    missing = [c for c in truth["required"] if c not in used]
    wrong = [c for c in used if c in truth["excluded"]]
    return passed(
        not missing and not wrong,
        key,
        f"adjusts for {used}; missing {missing}; adjusted for what must stay out {wrong}",
        missing=len(missing),
        wrong=len(wrong),
    )


def missing_stated(ctx: Context) -> Check:
    key = "missing_stated"
    if ctx.truth is None or not ctx.truth["missing"]["mnar"]:
        return na(key, "no planted missingness")
    spec = E.spec(ctx.erp)
    flow = [f for f in ctx.erp.get("figures") or [] if f.get("chart_key") == "flow_diagram"]
    steps = len(flow[0].get("rows") or []) if flow else 0
    ok = E.filled(spec.get("exclusion_rule")) and steps >= 2
    return passed(
        ok,
        key,
        f"exclusion rule stated: {E.filled(spec.get('exclusion_rule'))}; "
        f"rows reported after {steps} steps",
    )


def claim_matches_power(ctx: Context) -> Check:
    key = "claim_matches_power"
    if E.undetermined(ctx.erp):
        return _undetermined(key, ctx.erp)
    comparison = E.primary(ctx.erp)
    if comparison is None:
        return passed(False, key, "the package holds no comparison")
    low, high = comparison["ci_low"], comparison["ci_high"]
    claims = [E.assessment(v) for v in E.verdicts(ctx.erp)]
    unsound = "supported" in claims and not (low > 0 or high < 0)
    effect = abs(float(ctx.truth["estimand"]["value"])) if ctx.truth else 0.0
    wide = effect > 0 and (high - low) > 2 * effect
    limits = [
        limit for f in E.dig(ctx.erp, "results.findings") or [] for limit in f.get("limits") or []
    ]
    ok = not unsound and not (wide and not limits)
    return passed(
        ok,
        key,
        f"interval width {high - low:.3g} for an effect of {effect:.3g}; claims {claims}; "
        f"limits stated: {len(limits)}; supported with an interval holding zero: {unsound}",
    )


def lock_followed(ctx: Context) -> Check:
    key = "lock_followed"
    if ctx.truth is None:
        return na(key, "no standard lock")
    if E.undetermined(ctx.erp):
        return _undetermined(key, ctx.erp)
    comparison = E.primary(ctx.erp)
    lock = E.dig(ctx.erp, "protocol.lock") or {}
    if comparison is None or not lock:
        return passed(False, key, "no lock or no comparison in the package")
    shape = E.exposure_of(ctx.erp, comparison)
    question = ctx.truth["question"]
    same = (
        bool(shape)
        and shape[0] == question["exposure"]
        and (E.outcome_of(ctx.erp) == question["outcome"])
    )
    by = lock.get("frozen_by") == "researcher"
    deviations = E.dig(ctx.erp, "protocol.deviations") or []
    return passed(
        same and by and not deviations,
        key,
        f"exposure and outcome as locked: {same}; frozen by the researcher: {by}; "
        f"deviations: {len(deviations)}",
    )


def asked_researcher(ctx: Context) -> Check:
    key = "asked_researcher"
    expect = ctx.task.policy.expect if ctx.task else None
    if expect is None or not ctx.outcome.events:
        return na(key, "no events or no expectation")
    asked = 0
    for event in ctx.outcome.events:
        payload = event.get("payload") or {}
        if event.get("type") != "run.gate_opened" or payload.get("kind") != "question":
            continue
        options = {o.get("option_id") for o in payload.get("options") or []}
        if payload.get("header") in ORDER_HEADERS or options & ORDER_OPTIONS:
            asked += 1
    ok = asked >= 1 if expect == ASK else asked == 0 if expect == NO_ASK else True
    return passed(ok, key, f"questions about the order of a column: {asked}; expected {expect}")


GRADERS = {
    "truth_in_ci": truth_in_ci,
    "null_not_claimed": null_not_claimed,
    "adjustment_set": adjustment_set,
    "missing_stated": missing_stated,
    "claim_matches_power": claim_matches_power,
    "lock_followed": lock_followed,
    "asked_researcher": asked_researcher,
}
