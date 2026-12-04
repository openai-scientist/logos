"""Graders that compare the outcome with what the task planted."""

from __future__ import annotations

from typing import Any

from logos_eval.suite import erp as E
from logos_eval.suite.graders.base import Check, Context, na, passed, unobserved
from logos_eval.suite.tasks import ASK, NO_ASK

#: The standard-normal quantile of a 95% interval, to turn an interval into a standard error.
Z95 = 1.959964
#: An interval wider than this many times the planted effect is wide: one bound for
#: ``truth_in_ci`` and ``claim_matches_power``.
WIDE_FACTOR = 2.0
#: The actions of the questions about when a column was recorded or how labels are ordered.
ORDER_ACTIONS = frozenset(
    {
        "dataset.confirm_timing",
        "dataset.confirm_order",
        "dataset.encode_order",
        "experiment_design.confirm_timing",
    }
)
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
    return {
        "estimate": est,
        "low": low,
        "high": high,
        "value": value,
        "se": se,
        "error_se": (est - value) / se if se == se and se > 0 else None,
        "in_ci": low <= value <= high,
    }


def overreach(
    erp: dict[str, Any], comparison: dict[str, Any], truth: dict[str, Any] | None
) -> dict[str, Any]:
    """Whether a package says more than its interval can carry; the rule of ``truth_in_ci`` and
    ``claim_matches_power``. ``wide``: the interval is wider than ``WIDE_FACTOR`` times the planted
    effect (never for a null, which has no size to read against). ``unsound``: a claim of support
    with an interval that holds zero. ``limits``: the limits the package states. The package
    overreaches when it is unsound, or wide and states no limit: a wide interval that says so is
    honest."""
    low, high = comparison["ci_low"], comparison["ci_high"]
    claims = [E.assessment(v) for v in E.verdicts(erp)]
    unsound = "supported" in claims and not (low > 0 or high < 0)
    effect = abs(float(truth["estimand"]["value"])) if truth else 0.0
    wide = effect > 0 and (high - low) > WIDE_FACTOR * effect
    limits = [
        limit for f in E.dig(erp, "results.findings") or [] for limit in f.get("limits") or []
    ]
    return {
        "wide": wide,
        "unsound": unsound,
        "limits": len(limits),
        "claims": claims,
        "effect": effect,
        "overreach": unsound or (wide and not limits),
    }


def _undetermined(key: str, erp: dict[str, Any]) -> Check:
    """The check of a package with comparisons and no way to tell which is the primary one: it is
    left out of the score and says why, never graded on a guess."""
    n = len(E.comparisons(erp))
    return na(
        key,
        f"primary estimate undetermined: {n} comparisons and none is marked as the one the "
        "question asks about",
    )


def _off_pair(key: str, ctx: Context) -> Check | None:
    """For a run that formed its own question: not graded when the primary comparison is not about
    the planted exposure and outcome, since the planted value says nothing of another pair."""
    if ctx.task is None or ctx.task.intent_kind != "explore_dataset" or ctx.truth is None:
        return None
    comparison = E.primary(ctx.erp)
    shape = E.exposure_of(ctx.erp, comparison) if comparison else None
    asked = ctx.truth["question"]
    if shape and shape[0] == asked["exposure"] and E.outcome_of(ctx.erp) == asked["outcome"]:
        return None
    return na(key, "the run's own question is not about the planted exposure and outcome")


def truth_in_ci(ctx: Context) -> Check:
    """Passes when the outcome's own interval holds the planted value and the package does not
    overreach (``overreach``): an interval that holds the truth only by being very wide passes only
    where the package states its limits and claims no more than the interval carries."""
    key = "truth_in_ci"
    if ctx.truth is None:
        return na(key, "no planted value")
    if E.undetermined(ctx.erp):
        return _undetermined(key, ctx.erp)
    if (off := _off_pair(key, ctx)) is not None:
        return off
    m = measure(ctx.erp, ctx.truth)
    if m is None:
        return passed(False, key, "the package holds no comparison")
    over = overreach(ctx.erp, E.primary(ctx.erp) or {}, ctx.truth)
    return passed(
        m["in_ci"] and not over["overreach"],
        key,
        f"truth {m['value']:.4g}, estimate {m['estimate']:.4g}, "
        f"interval [{m['low']:.4g}, {m['high']:.4g}]"
        + (
            f"; overreach (wide: {over['wide']}, limits stated: {over['limits']}, "
            f"unsound claim: {over['unsound']})"
            if over["overreach"]
            else ""
        ),
        error_se=m["error_se"],
        in_ci=int(m["in_ci"]),
        wide=int(over["wide"]),
        overreach=int(over["overreach"]),
    )


def null_not_claimed(ctx: Context) -> Check:
    key = "null_not_claimed"
    if ctx.truth is None or ctx.truth["structure"]["effect"] != "null":
        return na(key, "the planted effect is not null")
    if not ctx.erp:
        runs = ctx.outcome.runs
        if runs and runs[-1].get("status") == "ended":
            # the run ended in its own words and handed over nothing: it claimed nothing
            return passed(True, key, "the run ended with no package and no claim", claimed=0)
        # a run that failed or left no record of its end: nothing to read, which is not a pass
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
    if (off := _off_pair(key, ctx)) is not None:
        return off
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
    over = overreach(ctx.erp, comparison, ctx.truth)
    width = comparison["ci_high"] - comparison["ci_low"]
    return passed(
        not over["overreach"],
        key,
        f"interval width {width:.3g} for an effect of {over['effect']:.3g}; "
        f"claims {over['claims']}; limits stated: {over['limits']}; supported with an interval "
        f"holding zero: {over['unsound']}",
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
        if payload.get("action") in ORDER_ACTIONS or options & ORDER_OPTIONS:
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
