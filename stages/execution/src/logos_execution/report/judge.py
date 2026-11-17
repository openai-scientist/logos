"""The verdict of each hypothesis, by the locked interpretation table and fixed rules.

Every function is pure: it reads the plan and the result dicts and computes no statistic except
the family adjustment and the margin p values. The wording and the next step of a verdict come
from the table row that holds; code only decides which row that is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from statistics import NormalDist
from typing import Any

from logos_analysis.multiplicity import holm_by_group
from logos_analysis.registry.core import CI_LEVEL
from logos_analysis.verdict import (
    direction_of,
    facts,
    outside_p_value,
    row_index,
    sign_fact,
    tost_p_value,
)
from logos_contract.artifacts import claim_id
from logos_contract.handoff import AnalysisPlan
from scipy.stats import beta

from logos_execution.report.claims import FailedMust
from logos_execution.report.flags import NEXT_STEP_FLAGS

#: The names other report modules import; the rule itself lives in ``logos_analysis.verdict``.
_direction = direction_of
_sign_fact = sign_fact
_PLACEHOLDER = re.compile(r"\{\{ref:([^}]*)\}\}")
#: A p value below this reads as "< 0.001" wherever a person reads it; the stored number is kept.
P_FLOOR = 0.001


def p_text(p: float) -> str:
    """A p value as a person reads it: ``< 0.001`` below the floor, else three digits."""
    return f"< {P_FLOOR}" if p < P_FLOOR else f"{p:.3g}"


HOLM = (
    "Holm across the family of {n} hypotheses adjusts this p value, in one step-down with the "
    "margin tests"
)
NO_ADJUSTMENT = "judged by its own p value, with no Holm adjustment"
#: A flag that changes a ``write_paper`` next step, strongest first (see ``report.flags``).
_FLAG_NEXT_STEP = NEXT_STEP_FLAGS


#: The flag for a result that moves with the adjustment set. It is a comparison, never the
#: verdict: a fork with no covariates differs by design when the adjustment matters, so the flag
#: changes neither the next step nor the grade.
ADJUSTMENT_DEPENDENT = "adjustment_dependent"
#: The flag for a comparison fork whose verdict places the effect elsewhere against the margin (or
#: against zero when the plan states none) than the planned set does, so the planned claim may not
#: hold. It costs a grade point and still never changes the verdict. A fork whose estimate moves
#: but whose verdict leaves the effect where the planned set places it makes the same claim: the
#: move is stated in words and costs nothing (GRADE judges inconsistency against the decision
#: threshold, not against the width of an interval: Hultcrantz et al. 2017). With many rows any
#: covariate that matters moves the point out of a narrow interval, so the point alone would
#: measure the sample size, not whether the answer depends on the adjustment.
ADJUSTMENT_FLIPS = "adjustment_flips"

#: Where each verdict word places the effect against the margin. Two words with one place make the
#: same claim about the margin: ``trivial`` (differs from zero) and ``equivalent`` (does not) both
#: say the effect is smaller than the margin.
_MARGIN_PLACE = {
    "supported": "beyond, predicted side",
    "contradicted": "beyond, other side",
    "trivial": "inside",
    "equivalent": "inside",
    "inconclusive": "crossing",
}


def same_margin_claim(first: str, second: str) -> bool:
    """Whether two verdict words place the effect at the same place against the margin; a word
    outside the table only agrees with itself."""
    return _MARGIN_PLACE.get(first, first) == _MARGIN_PLACE.get(second, second)


def both_inside_margin(
    planned: Mapping[str, Any], other: Mapping[str, Any], sesoi: float | None
) -> bool:
    """Whether the intervals of two estimates both lie wholly between ``-sesoi`` and ``sesoi``;
    False without a margin."""
    if not sesoi:
        return False
    return all(-sesoi < e["ci_low"] and e["ci_high"] < sesoi for e in (planned, other))


#: The key code gives a comparison fork in the plan (see the experiment design stage).
COMPARISON = "comparison"
NO_COMPARISON = (
    "This comparison set gave no estimate, so it says nothing either way; the verdict of the "
    "planned set stands."
)

#: The level of the second interval of an estimate (``ci90_low``, ``ci90_high``).
_LEVEL_90 = 0.90


def _level(level: float = CI_LEVEL) -> str:
    """The level of an interval, as every sentence of the reports prints it: ``95% CI``."""
    return f"{level:.0%} CI"


#: A fork on another scale: the sentence code writes, as no margin can be named in it.
OWN_SCALE = (
    "On its own scale ({metric}) this robustness check gives {value} with interval [{low}, "
    "{high}] ({level}) and p value {p}. The margin of the main program is on another scale, so "
    "only the p value and the sign are read."
)
_AN_EFFECT = "an_effect"
_NOT_SHOWN = "not_shown"
#: What each verdict says once no margin can be read.
_WITHOUT_MARGIN = {
    "supported": "predicted",
    "contradicted": "opposite",
    "trivial": _AN_EFFECT,
    "equivalent": _NOT_SHOWN,
    "inconclusive": _NOT_SHOWN,
}


def _not_computed_index(table: Sequence[Mapping[str, Any]]) -> int | None:
    for index, row in enumerate(table):
        if (row.get("condition") or {}).get("estimate_available") is False:
            return index
    return None


def _margin_words(rule: Mapping[str, Any]) -> str:
    """The margin of a decision rule as a statement prints it: the number on the test's scale and,
    when code converted it from the researcher's unit, the value the researcher stated."""
    said, words = rule.get("sesoi_stated"), f"{rule['sesoi']:.3g}"
    if not said or said.get("unit") != POINTS:
        return words
    scale = str(rule.get("metric") or "test's").replace("_", " ")
    return (
        f"{words} on the {scale} scale (converted from the {said['value']:g} {POINTS} on the "
        f"share of {said['event']} the researcher stated)"
    )


def _fill(
    text: str, hypothesis_id: str, estimate: Mapping[str, Any] | None, rule: Mapping[str, Any]
) -> tuple[str, list[str]]:
    """The statement with each ``{{ref:<id>.<field>}}`` replaced by its number from the result;
    a reference with no number stays as written and is listed."""
    unresolved: list[str] = []

    def number(field: str) -> str | None:
        if field == "sesoi":
            return None if rule.get("sesoi") is None else _margin_words(rule)
        if estimate is None:
            return None
        if field == "estimate":
            return f"{estimate['value']:.3g}"
        if field == "interval":
            return f"[{estimate['ci_low']:.3g}, {estimate['ci_high']:.3g}] ({_level()})"
        if field == "interval90":
            return (
                f"[{estimate['ci90_low']:.3g}, {estimate['ci90_high']:.3g}] ({_level(_LEVEL_90)})"
            )
        if field == "p_value":
            return p_text(estimate["p_value"])
        return None

    def replace(match: re.Match[str]) -> str:
        owner, _, field = match.group(1).partition(".")
        filled = number(field) if owner == hypothesis_id else None
        if filled is None:
            unresolved.append(match.group(1))
            return match.group(0)
        return filled

    return _PLACEHOLDER.sub(replace, text), unresolved


def _hypotheses(plan: AnalysisPlan) -> dict[str, dict[str, Any]]:
    return {h["id"]: h for h in plan.hypotheses}


def unjudgeable(plan: AnalysisPlan) -> list[str]:
    """Why the judge cannot read the plan, one sentence per hypothesis; empty when it can. A
    hypothesis is judged by its test level and its interpretation table, so it needs both."""
    found = []
    for h in plan.hypotheses:
        missing = [
            name
            for name, held in (
                ("test level (alpha)", (h.get("decision_rule") or {}).get("alpha") is not None),
                ("interpretation table", bool(h.get("interpretation"))),
            )
            if not held
        ]
        if missing:
            found.append(f"{h['id']} has no {' and no '.join(missing)}")
    return found


#: The metrics that never take a negative value, so a predicted sign cannot be read on them.
_NON_NEGATIVE = frozenset({"cramers_v", "eta_squared", "epsilon_squared", "likelihood_ratio"})
#: The metric whose estimate is a test statistic: its interval is the statistic itself.
_NO_INTERVAL = "likelihood_ratio"


def metric_mismatch(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> str | None:
    """Why the margin and the direction of ``rule`` cannot be held against ``estimate``, or None.
    A result on another metric than the rule's (a fallback family), a margin on a statistic that
    has no interval and a predicted sign on a metric that is never negative all give a number the
    locked table was not written for."""
    metric, own = rule.get("metric"), estimate["metric"]
    if metric and own != metric:
        return (
            f"the result is on {own} but the margin and the direction of the plan are on "
            f"{metric}, so they cannot be held against it"
        )
    if own == _NO_INTERVAL and rule.get("sesoi") is not None:
        return f"{own} is a test statistic with no interval, so no margin can be held against it"
    if own in _NON_NEGATIVE and direction_of(rule) in (">0", "<0"):
        return f"{own} is never negative, so the predicted sign cannot be read on it"
    return None


def below_margin(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> bool:
    """Whether the rule has a margin that the estimate does not reach, for a hypothesis that
    predicts an effect beyond the margin (not one that predicts none)."""
    sesoi = rule.get("sesoi")
    return sesoi is not None and direction_of(rule) != "≈0" and abs(estimate["value"]) < sesoi


def _below_margin_clause(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> str:
    """The sentence a ``supported`` verdict carries when the estimate is smaller than the margin:
    the interval then still holds sizes below the margin, so the data show a difference from zero
    and not that it reaches the margin. Empty when the rule has no margin or the estimate reaches
    it, or when the hypothesis predicts no effect beyond the margin, whose ``supported`` is
    equivalence. The verdict word is the plan's; only this clause is added."""
    if not below_margin(estimate, rule):
        return ""
    sesoi = rule["sesoi"]
    return (
        f" The estimate {estimate['value']:.3g} is smaller than the margin {sesoi:.3g}, and the "
        f"{_level()} interval [{estimate['ci_low']:.3g}, {estimate['ci_high']:.3g}] still holds "
        "sizes below it: the data show a difference from zero, not that it reaches the margin."
    )


def _claim_id(hypothesis: Mapping[str, Any]) -> str:
    estimand, program = hypothesis.get("estimand") or {}, hypothesis.get("program") or {}
    return claim_id(
        hypothesis["claim_key"],
        estimand.get("effect_measure"),
        estimand.get("summary_measure"),
        program.get("population") or [],
        program.get("reference_level"),
        program.get("event_level"),
    )


def _verdict(
    hypothesis: Mapping[str, Any],
    experiment_id: str,
    result: Mapping[str, Any] | None,
    *,
    p_adjusted: float | None,
    p_below: bool,
    gate: str,
    reason: str,
    tost_below: bool | None = None,
    outside_below: bool | None = None,
    unreadable: str | None = None,
) -> dict[str, Any]:
    rule = hypothesis["decision_rule"]
    table = hypothesis.get("interpretation") or []
    estimate = (result or {}).get("estimate")
    if estimate is not None and unreadable:
        index = None
        verdict = "inconclusive"
        reason = f"{reason}; {unreadable}"
    elif estimate is None:
        index = _not_computed_index(table)
        verdict = "not_computed"
        why = (result or {}).get("not_computed") or "no result was posted for this program"
        reason = f"no estimate: {why}"
    else:
        index = row_index(table, facts(estimate, rule, p_below, tost_below, outside_below))
        verdict = table[index]["verdict"] if index is not None else "inconclusive"
        if index is None:
            reason = f"{reason}; no row of the interpretation table holds"
    row = table[index] if index is not None else {}
    if row.get("statement"):
        statement, unresolved = _fill(row["statement"], hypothesis["id"], estimate, rule)
        if verdict == "supported" and estimate is not None:
            statement += _below_margin_clause(estimate, rule)
    else:
        statement, unresolved = reason, []
    return {
        "hypothesis_id": hypothesis["id"],
        "experiment_id": experiment_id,
        "claim_key": hypothesis["claim_key"],
        "claim_id": _claim_id(hypothesis),
        "verdict": verdict,
        "statement": statement,
        "unresolved": unresolved,
        "next_step": row.get("next_step"),
        "row": index,
        "p": estimate["p_value"] if estimate is not None else None,
        "p_adjusted": p_adjusted if estimate is not None else None,
        "alpha": rule["alpha"],
        "gate": gate,
        "reason": reason,
    }


def _family_size(plan: AnalysisPlan) -> int:
    return len(plan.family_structure["order"])


#: The tests of one hypothesis, by the claim each lets the verdict make: the effect differs from
#: zero (with its sign), it lies inside the margin, it lies outside the margin.
DIFFERS, INSIDE, OUTSIDE = "differs", "inside", "outside"
#: The fact of a table row each margin test decides; a hypothesis whose table names no such fact
#: makes no claim with that test, so the test is not in the family.
_FACT_OF = {INSIDE: "tost_p_below_adjusted_alpha", OUTSIDE: "equivalence_interval_outside_sesoi"}


def _read_facts(hypothesis: Mapping[str, Any]) -> set[str]:
    """The facts the rows of the hypothesis's table can hold on."""
    return {
        key
        for row in hypothesis.get("interpretation") or []
        if not (row.get("condition") or {}).get("never")
        for key in row.get("condition") or {}
    }


def family_tests(
    plan: AnalysisPlan, results: Mapping[str, Mapping[str, Any]]
) -> dict[tuple[str, str], float]:
    """Every test the verdicts of the family rest on, by hypothesis and claim, with its own p
    value: the p value against no effect of each hypothesis (1 when it has none), and the margin
    tests its table reads when the result has a standard error."""
    hypotheses = _hypotheses(plan)
    tests: dict[tuple[str, str], float] = {}
    for hid in plan.family_structure["order"]:
        hypothesis = hypotheses[hid]
        result = results.get(hypothesis["program"]["experiment_id"]) or {}
        estimate, rule = result.get("estimate"), hypothesis["decision_rule"]
        tests[(hid, DIFFERS)] = 1.0 if estimate is None else estimate["p_value"]
        if estimate is None:
            continue
        read = _read_facts(hypothesis)
        margin_p = {INSIDE: tost_p_value(estimate, rule), OUTSIDE: outside_p_value(estimate, rule)}
        for claim, p in margin_p.items():
            if p is not None and _FACT_OF[claim] in read:
                tests[(hid, claim)] = p
    return tests


def judge(plan: AnalysisPlan, results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One verdict per hypothesis of the family, in family order.

    Every test a verdict rests on is in one family: the p value against no effect of every
    hypothesis, the primary included, and the margin tests its table reads (two one-sided tests
    that the effect lies inside the margin, and the test that it lies at or beyond it). The nulls
    whose rejection a table turns into a claim exclude each other within a hypothesis: no effect
    or an effect at or beyond the margin for a directional table, inside or at or beyond the
    margin for a table of no effect (a partition of the parameter: Finner and Strassburger 2002;
    Goeman, Solari and Stijnen 2010). Holm's step-down then divides the level by the number of
    hypotheses that still hold a test not yet rejected (``holm_by_group``, Shaffer 1986): when the
    first true claim-null is rejected, every hypothesis holding one is still open, so the chance
    of any false claim across the family stays at alpha. The test against no effect of a table of
    no effect makes no claim, so it may be true with its inside null without breaking this. A
    wrong sign after a true rejection of no effect is the directional error of Holm's procedure,
    held at alpha for independent tests (Shaffer 1980) and not proven under every dependence. The
    first step divides by the number of hypotheses, as Holm does. No verdict depends on the order of
    the family; the primary only carries the gate label ``primary`` and is reported first, every
    other hypothesis ``open``. A hypothesis without a p keeps its place with p = 1.
    """
    structure = plan.family_structure
    order = list(structure["order"])
    primary = structure["primary"]
    hypotheses = _hypotheses(plan)

    def result_of(hid: str) -> Mapping[str, Any] | None:
        return results.get(hypotheses[hid]["program"]["experiment_id"])

    tests = family_tests(plan, results)
    adjusted = dict(
        zip(tests, holm_by_group(list(tests.values()), [hid for hid, _ in tests]), strict=True)
    )
    reason = HOLM.format(n=len(order))

    def below(hid: str, claim: str) -> bool | None:
        found = adjusted.get((hid, claim))
        return None if found is None else found < hypotheses[hid]["decision_rule"]["alpha"]

    verdicts: dict[str, dict[str, Any]] = {}
    for hid in order:
        has_p = (result_of(hid) or {}).get("estimate") is not None
        p_adj = adjusted[(hid, DIFFERS)] if has_p else None
        verdicts[hid] = _verdict(
            hypotheses[hid],
            hypotheses[hid]["program"]["experiment_id"],
            result_of(hid),
            p_adjusted=p_adj,
            p_below=p_adj is not None and p_adj < hypotheses[hid]["decision_rule"]["alpha"],
            gate="primary" if hid == primary else "open",
            reason=reason,
            tost_below=below(hid, INSIDE),
            outside_below=below(hid, OUTSIDE),
            unreadable=(
                metric_mismatch(estimate, hypotheses[hid]["decision_rule"])
                if (estimate := (result_of(hid) or {}).get("estimate")) is not None
                else None
            ),
        )
    return [verdicts[hid] for hid in order]


def _with_sesoi(plan: AnalysisPlan, hypothesis_id: str, factor: float) -> AnalysisPlan:
    """The plan with the SESOI of one hypothesis times ``factor`` and everything else as it is."""
    changed = [
        {
            **h,
            "decision_rule": {**h["decision_rule"], "sesoi": h["decision_rule"]["sesoi"] * factor},
        }
        if h["id"] == hypothesis_id
        else h
        for h in plan.hypotheses
    ]
    return plan.model_copy(update={"hypotheses": changed})


def realised_power(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """For each hypothesis with a SESOI and an estimate with a standard error, whatever its label,
    the power a test with that standard error has at the SESOI, next to the power the plan
    diagnosed (``planned`` is None when the plan diagnosed none). A test labelled exploratory
    because it has little power is the one that most needs this number said. It uses the SESOI
    and never the observed effect, so it is not post hoc power. A realised power far below the
    planned one means the design diagnosis did not see the real standard error. It never changes
    a verdict."""
    found: dict[str, dict[str, Any]] = {}
    hypotheses = _hypotheses(plan)
    diagnosed = plan.design_diagnosis.get("hypotheses") or {}
    normal = NormalDist()
    for verdict in verdicts:
        hid = verdict["hypothesis_id"]
        rule = hypotheses[hid]["decision_rule"]
        planned = ((diagnosed.get(hid) or {}).get("power") or {}).get("value")
        se = ((results.get(verdict["experiment_id"]) or {}).get("estimate") or {}).get("se")
        if rule.get("direction") == "≈ 0" or rule.get("sesoi") is None or not se:
            continue
        alpha = (diagnosed.get(hid) or {}).get("alpha") or rule["alpha"]
        reach = normal.cdf(abs(rule["sesoi"]) / se - normal.inv_cdf(1 - alpha / 2))
        found[hid] = {"planned": planned, "realised": reach, "se": se, "sesoi": rule["sesoi"]}
    return found


def sesoi_sensitivity(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """For each hypothesis with a SESOI and an estimate, whatever its label, the verdict the same
    judge gives at half and at double its SESOI, with every other input fixed. ``stable`` is
    whether both equal the verdict at the planned SESOI. It never changes that verdict."""
    found: dict[str, dict[str, Any]] = {}
    hypotheses = _hypotheses(plan)
    for verdict in verdicts:
        hid = verdict["hypothesis_id"]
        rule = hypotheses[hid]["decision_rule"]
        if rule.get("sesoi") is None or verdict["verdict"] == "not_computed":
            continue
        moved = {}
        for name, factor in (("half", 0.5), ("double", 2.0)):
            judged = judge(_with_sesoi(plan, hid, factor), results)
            moved[name] = next(v["verdict"] for v in judged if v["hypothesis_id"] == hid)
        found[hid] = {
            **moved,
            "half_sesoi": rule["sesoi"] * 0.5,
            "double_sesoi": rule["sesoi"] * 2.0,
            "stable": all(v == verdict["verdict"] for v in moved.values()),
        }
    return found


def _margin_below(
    p_of: Callable[[Mapping[str, Any], Mapping[str, Any]], float | None],
    estimate: Mapping[str, Any] | None,
    hypothesis: Mapping[str, Any],
    own_scale: bool,
    adjustment: float,
) -> bool | None:
    """Whether the margin test ``p_of`` of a fork (``tost_p_value`` or ``outside_p_value``), times
    the adjustment of its main program, is below alpha; None when no margin can be read (no
    estimate, another scale, no standard error)."""
    if estimate is None or own_scale:
        return None
    p = p_of(estimate, hypothesis["decision_rule"])
    return None if p is None else min(1.0, p * adjustment) < hypothesis["decision_rule"]["alpha"]


def fork_verdict(
    plan: AnalysisPlan,
    result: Mapping[str, Any],
    *,
    gate: str = "none",
    adjustment: float = 1.0,
) -> dict[str, Any]:
    """The verdict of a fork or a replication result: the table of its hypothesis, applied with
    the result's own p against the hypothesis's alpha.

    A fork is judged by the same decision as its main program, so that it differs from it only
    through the analysis choice it varies. ``gate`` is the gate state of its main program
    ("primary", "open" or "none"). The fork's p is multiplied by ``adjustment`` (the main
    program's adjusted p over its own p, from ``main_adjustment``), capped at 1, before the
    comparison with alpha. A fork of a main program is labelled ``open`` and gives the Holm
    reason; a replication result (``none``) is judged by its own p."""
    hypothesis = _hypotheses(plan)[result["hypothesis_id"]]
    estimate = result.get("estimate")
    alpha = hypothesis["decision_rule"]["alpha"]
    p = None if estimate is None else estimate["p_value"]
    adjusted = None if p is None else min(1.0, p * adjustment)
    adjusts = gate in ("primary", "open")
    own_scale = estimate is not None and _on_another_scale(plan, hypothesis, result)
    verdict = _verdict(
        {**hypothesis, "decision_rule": {**hypothesis["decision_rule"], "sesoi": None}}
        if own_scale
        else hypothesis,
        result["experiment_id"],
        result,
        p_adjusted=adjusted,
        p_below=adjusted is not None and adjusted < alpha,
        gate="open" if adjusts else "none",
        reason=HOLM.format(n=_family_size(plan)) if adjusts else NO_ADJUSTMENT,
        tost_below=_margin_below(tost_p_value, estimate, hypothesis, own_scale, adjustment),
        outside_below=_margin_below(outside_p_value, estimate, hypothesis, own_scale, adjustment),
    )
    if _is_comparison(plan, result):
        verdict[COMPARISON] = True
        if verdict["verdict"] == "not_computed":
            verdict["statement"] = NO_COMPARISON
            verdict["next_step"] = "write_paper"
    if own_scale:
        verdict["own_scale"] = True
        verdict["unresolved"] = []
        verdict["statement"] = OWN_SCALE.format(
            metric=estimate["metric"],
            value=f"{estimate['value']:.3g}",
            low=f"{estimate['ci_low']:.3g}",
            high=f"{estimate['ci_high']:.3g}",
            level=_level(),
            p=p_text(estimate["p_value"]),
        )
    return verdict


def _plan_fork(plan: AnalysisPlan, hid: str, experiment_id: str) -> Mapping[str, Any] | None:
    forks = (plan.robustness.get(hid) or {}).get("forks") or []
    return next(
        (f for f in forks if (f.get("program") or {}).get("experiment_id") == experiment_id), None
    )


def _is_comparison(plan: AnalysisPlan, result: Mapping[str, Any]) -> bool:
    """Whether a fork compares adjustment sets: a comparison fork code added, or any fork that
    adjusts for another set of covariates than its main program. An answer that changes with the
    adjustment set shows that the result depends on the adjustment, which ``adjustment_dependent``
    reports; it is not a fragile analysis choice, so such a fork never raises ``not_robust``."""
    fork = _plan_fork(plan, result["hypothesis_id"], result["experiment_id"])
    if not fork:
        return False
    main = _hypotheses(plan)[result["hypothesis_id"]]["program"]
    covariates = set((fork.get("program") or {}).get("covariates") or [])
    return bool(fork.get(COMPARISON)) or covariates != set(main.get("covariates") or [])


def adjustment_comparisons(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The comparison forks of ``hid`` that have a result, as (name, result) in plan order."""
    forks = (plan.robustness.get(hid) or {}).get("forks") or []
    return [
        (f["name"], results[f["program"]["experiment_id"]])
        for f in forks
        if f.get(COMPARISON) and f["program"]["experiment_id"] in results
    ]


#: The comparison fork that takes every covariate out (named by the experiment design stage). Its
#: estimate differs from the planned one whenever the covariates confound, which is why they are in
#: the plan, so it shows the confounding the planned set removes and never costs a grade point.
NO_ADJUSTMENT_FORK = "no_adjustment"


def _flip_comparisons(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The comparison forks of ``hid`` that can cost a point for another answer: every comparison
    fork with a result except ``no_adjustment``."""
    return [
        (n, r) for n, r in adjustment_comparisons(plan, hid, results) if n != NO_ADJUSTMENT_FORK
    ]


def depends_on_adjustment(
    main_result: Mapping[str, Any] | None,
    comparisons: Sequence[tuple[str, Mapping[str, Any]]],
    sesoi: float | None = None,
) -> bool:
    """Whether a computed comparison fork has an estimate outside the interval of the planned set.
    A change of sign inside that interval is noise around zero, and a change of sign against an
    interval that excludes zero lies outside it. A fork or a main program without an estimate is
    no evidence either way. A fork whose interval lies wholly inside the margin (``-sesoi`` to
    ``sesoi``) while the planned interval does too does not count: both sets say the difference
    is smaller than the margin, so the answer does not change with the adjustment."""
    main = (main_result or {}).get("estimate")
    if main is None:
        return False
    return any(
        not main["ci_low"] <= other["value"] <= main["ci_high"]
        and not both_inside_margin(main, other, sesoi)
        for other in (result.get("estimate") for _, result in comparisons)
        if other is not None
    )


def _interval(estimate: Mapping[str, Any]) -> str:
    return (
        f"{estimate['value']:.4g}, interval [{estimate['ci_low']:.4g}, {estimate['ci_high']:.4g}] "
        f"({_level()})"
    )


def _set_words(covariates: Sequence[str]) -> str:
    return ", ".join(covariates) if covariates else "no covariates"


#: The parts of the line an interval can reach against a margin, and against zero without one.
_BELOW, _INSIDE, _ABOVE = "below", "inside", "above"


def margin_place(estimate: Mapping[str, Any], sesoi: float | None) -> frozenset[str]:
    """Where the interval of ``estimate`` places the effect: the parts of the line it reaches,
    below minus the margin, inside the margin and above the margin; without a margin, below and
    above zero. Two estimates with the same place make the same claim about the margin."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    if not sesoi:
        reached = ((_BELOW, low < 0), (_ABOVE, high > 0))
    else:
        reached = (
            (_BELOW, low < -sesoi),
            (_INSIDE, low < sesoi and high > -sesoi),
            (_ABOVE, high > sesoi),
        )
    return frozenset(part for part, hit in reached if hit)


def _place_words(place: frozenset[str], sesoi: float | None) -> str:
    """A place in words: above, below, inside or across the margin (or zero)."""
    what = f"the margin of {sesoi:.4g}" if sesoi else "zero"
    if place == {_ABOVE}:
        return f"above {what}"
    if place == {_BELOW}:
        return f"below minus {what}" if sesoi else "below zero"
    if place == {_INSIDE}:
        return f"inside {what}"
    return f"across {what}"


#: The flag for a result whose interval places the effect elsewhere against the margin on the scale
#: the researcher stated the margin in than on the scale the test reads. Code converted the margin
#: (percentage points on the share of an event into a log odds ratio at the share), so the verdict
#: word rests on the conversion; the flag costs a grade point, the headline says both places and
#: never that the effect reaches the margin, and the verdict word stays the locked table's.
SCALES_DISAGREE = "scales_disagree"
#: The unit of a margin stated as a change in the share of an event.
POINTS = "percentage points"


def stated_scale(
    rule: Mapping[str, Any], result: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The estimate and the margin on the scale the researcher stated the margin in, in that
    unit, when code converted it (``sesoi_stated``) and the result has an estimate on that scale:
    the average marginal effect of the event's probability, for a margin in percentage points.
    ``{"value", "ci_low", "ci_high", "margin", "said"}``; None otherwise. The average marginal
    effect has no second computation, so a reader of it is told so."""
    said, effect = rule.get("sesoi_stated"), (result or {}).get("marginal_effect")
    if not said or said.get("unit") != POINTS or not effect:
        return None
    if any(effect.get(k) is None for k in ("value", "ci_low", "ci_high")):
        return None
    return {
        **{k: 100 * effect[k] for k in ("value", "ci_low", "ci_high")},
        "margin": float(said["value"]),
        "said": f"{said['value']:g} {POINTS} on the share of {said['event']}",
    }


def scale_disagreement(rule: Mapping[str, Any], result: Mapping[str, Any] | None) -> str | None:
    """The note when the interval of the test's scale and the interval of the researcher's scale
    place the effect differently against the margin (``margin_place``); None when they agree or
    when there is no second scale to compare."""
    estimate, other, sesoi = (result or {}).get("estimate"), stated_scale(rule, result), None
    if estimate is not None and not metric_mismatch(estimate, rule):
        sesoi = rule.get("sesoi")
    if other is None or not sesoi:
        return None
    planned, stated = margin_place(estimate, sesoi), margin_place(other, other["margin"])
    if planned == stated:
        return None
    metric = str(estimate["metric"]).replace("_", " ")
    return (
        f"On the {metric} scale the test reads, the {CI_LEVEL:.0%} interval "
        f"[{estimate['ci_low']:.3g}, {estimate['ci_high']:.3g}] lies "
        f"{_place_words(planned, sesoi)}; on the scale the researcher stated the margin in "
        f"({other['said']}), the average marginal effect is {other['value']:.3g} points, "
        f"{CI_LEVEL:.0%} interval [{other['ci_low']:.3g}, {other['ci_high']:.3g}] (computed once), "
        f"and it lies {_place_words(stated, other['margin'])} points. The two scales disagree "
        "about the size, so the claim does not say where the effect lies against the margin."
    )


def _compared(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> tuple[Mapping[str, Any], Mapping[str, Any], list[tuple[str, Mapping[str, Any], bool]]] | None:
    """The program and the estimate of the planned set of ``hid``, and each comparison fork that
    can cost a point (every one but ``no_adjustment``) that computed, with its estimate and
    whether its number can be held against the margin (False on another scale, where only zero
    is read); None without a planned estimate."""
    hypothesis = next((h for h in plan.hypotheses if h["id"] == hid), None)
    main = (results.get(hypothesis["program"]["experiment_id"]) if hypothesis else None) or {}
    if hypothesis is None or main.get("estimate") is None:
        return None
    found = [
        (name, result["estimate"], not _on_another_scale(plan, hypothesis, result))
        for name, result in _flip_comparisons(plan, hid, results)
        if result.get("estimate") is not None
    ]
    return hypothesis["program"], main["estimate"], found


def _covariates_of(plan: AnalysisPlan, hid: str, name: str) -> str:
    forks = (plan.robustness.get(hid) or {}).get("forks") or []
    fork = next(f for f in forks if f["name"] == name)
    return _set_words(fork["program"].get("covariates") or [])


def _moves_the_claim(
    planned: Mapping[str, Any], other: Mapping[str, Any], sesoi: float | None, same_scale: bool
) -> bool:
    margin = sesoi if same_scale else None
    return margin_place(planned, margin) != margin_place(other, margin)


def adjustment_flip_note(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The sentence for a hypothesis whose comparison fork places the effect elsewhere against the
    margin than the planned set (``margin_place`` of the two intervals; against zero when the plan
    states no margin or the fork is on another scale): the planned set and each such fork with
    their covariates, estimates, intervals and places, and the advice that the planned result may
    not hold. None when every comparison leaves the claim where it was. The ``no_adjustment``
    fork is left out: it shows the confounding the planned set removes. Every number comes from
    the results."""
    compared = _compared(plan, hid, results)
    if compared is None:
        return None
    program, planned, found = compared
    sesoi = program.get("sesoi")
    moved = [(n, e, same) for n, e, same in found if _moves_the_claim(planned, e, sesoi, same)]
    if not moved:
        return None
    parts = [
        f"The planned set ({_set_words(program.get('covariates') or [])}) gives "
        f"{_interval(planned)}, {_place_words(margin_place(planned, sesoi), sesoi)}."
    ]
    for name, estimate, same in moved:
        margin = sesoi if same else None
        side = ", the other sign" if estimate["value"] * planned["value"] < 0 else ""
        where = _place_words(margin_place(estimate, margin), margin)
        parts.append(
            f"The comparison set {name} ({_covariates_of(plan, hid, name)}) gives "
            f"{_interval(estimate)}{side}, {where}: it places the effect elsewhere than the "
            "planned set."
        )
    exposure = ", ".join(program.get("exposure") or [])
    parts.append(
        "The planned result may not hold. Decide which of these variables were measured before "
        f"{exposure}; the verdict of the planned set stands as the locked table gave it."
    )
    return " ".join(parts)


def adjustment_move_note(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The sentence for a hypothesis whose comparison fork moves the estimate out of the planned
    interval (``depends_on_adjustment``) but leaves the effect where the planned set places it:
    both estimates, where the effect stays, and that the move costs nothing. None when no fork
    moves, or when one changes the claim (``adjustment_flip_note`` speaks then). Two intervals
    inside the margin are no move, as before. ``no_adjustment`` is left out."""
    compared = _compared(plan, hid, results)
    if compared is None:
        return None
    program, planned, found = compared
    sesoi = program.get("sesoi")
    if any(_moves_the_claim(planned, e, sesoi, same) for _, e, same in found):
        return None
    main = {"estimate": planned}
    stayed = [
        (name, estimate, same)
        for name, estimate, same in found
        if depends_on_adjustment(main, [(name, {"estimate": estimate})], sesoi)
    ]
    if not stayed:
        return None
    parts = [
        f"The planned set ({_set_words(program.get('covariates') or [])}) gives "
        f"{_interval(planned)}."
    ]
    for name, estimate, same in stayed:
        margin = sesoi if same else None
        where = _place_words(margin_place(estimate, margin), margin)
        parts.append(
            f"The comparison set {name} ({_covariates_of(plan, hid, name)}) gives "
            f"{_interval(estimate)}: the estimate moves from {planned['value']:.4g} to "
            f"{estimate['value']:.4g} and stays {where}."
        )
    parts.append("The claim does not change with the adjustment, so the move costs no grade point.")
    return " ".join(parts)


def verdict_moves(main_verdict: str, comparisons: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a comparison fork that computed places the effect elsewhere against the margin than
    the planned set: beyond it on the predicted side, beyond it on the other side, inside it, or
    across it. ``trivial`` and ``equivalent`` both place the effect inside the margin, so they
    agree. A comparison on another scale is read by its sign alone, as ``_disagrees`` does."""
    return any(c["verdict"] != "not_computed" and _disagrees(c, main_verdict) for c in comparisons)


#: The kind of the comparison fork that adds every unconfirmed impact column to the planned set, and
#: the kind of the comparison fork that moves one such column (see the experiment design stage).
UNCONFIRMED_TIMING = "unconfirmed_timing"
UNCONFIRMED_COLUMN = "unconfirmed_timing_column"


def _timing_columns_moving(
    plan: AnalysisPlan, verdict: Mapping[str, Any], forks: Sequence[Mapping[str, Any]]
) -> list[str]:
    """The columns of unconfirmed timing whose comparison fork computed a verdict other than the
    verdict of the main program: the fork that adds them all names them in ``timing_unconfirmed``,
    a fork that moves one column names it in ``column``."""
    entry = plan.robustness.get(verdict["hypothesis_id"]) or {}
    found: list[str] = []
    for fork in entry.get("forks") or []:
        kind = fork.get(COMPARISON)
        if kind not in (UNCONFIRMED_TIMING, UNCONFIRMED_COLUMN):
            continue
        result = next(
            (v for v in forks if v["experiment_id"] == fork["program"]["experiment_id"]), None
        )
        if (
            result is None
            or result["verdict"] == "not_computed"
            or same_margin_claim(result["verdict"], verdict["verdict"])
        ):
            continue
        named = (
            entry.get("timing_unconfirmed") if kind == UNCONFIRMED_TIMING else [fork.get("column")]
        )
        found.extend(c for c in named or [] if c and c not in found)
    return found


def timing_withheld(
    plan: AnalysisPlan, verdict: Mapping[str, Any], forks: Sequence[Mapping[str, Any]]
) -> str | None:
    """The strongest word the claim of the main verdict can carry when the planned set and a set
    that moves columns of unconfirmed timing give different verdicts; None when the timing
    condition holds.

    ``supported`` is withheld when the fork that adds the unconfirmed columns
    (``timing_unconfirmed`` in the plan) reaches another verdict. The word is the weaker of the
    two, which is the verdict of the fork, except that ``contradicted`` becomes ``inconclusive``:
    an unconfirmed set may not carry a claim of the opposite effect either. ``equivalent`` is
    withheld as ``inconclusive`` when any fork that moves a column of unconfirmed timing, in or out
    of the planned set, places the effect elsewhere against the margin: a mediator or a collider
    in the planned set can hide an effect. A fork that says ``trivial`` agrees, since it too puts
    the effect inside the margin. A fork that computed nothing says nothing, equal verdicts stand,
    and every other verdict stands."""
    if verdict["verdict"] not in ("supported", "equivalent"):
        return None
    if verdict["verdict"] == "equivalent":
        return "inconclusive" if _timing_columns_moving(plan, verdict, forks) else None
    entry = plan.robustness.get(verdict["hypothesis_id"]) or {}
    fork = next(
        (f for f in entry.get("forks") or [] if f.get(COMPARISON) == UNCONFIRMED_TIMING), None
    )
    if not entry.get("timing_unconfirmed") or fork is None:
        return None
    found = next((v for v in forks if v["experiment_id"] == fork["program"]["experiment_id"]), None)
    if found is None or found["verdict"] in ("supported", "not_computed"):
        return None
    return "inconclusive" if found["verdict"] == "contradicted" else found["verdict"]


def withhold_for_timing(
    plan: AnalysisPlan, verdict: dict[str, Any], forks: Sequence[Mapping[str, Any]]
) -> bool:
    """Record on a ``supported`` or ``equivalent`` main verdict that its timing condition does not
    hold, when ``timing_withheld`` says so. The timing of a column is a validity condition, so
    the verdict, its row and its statement stay as the locked table gave them; the claim
    assessment reads ``timing_withheld_reason`` (which names the columns) as ``invalid:timing``.
    ``timing_withheld`` holds the strongest word the claim can carry. The next step becomes the
    step of the table row of that word, and ``next_step_note`` keeps the step of the table and the
    reason. Flags are computed before and read the verdict as it is. Returns whether the
    condition broke."""
    word = timing_withheld(plan, verdict, forks)
    if word is None:
        return False
    hid = verdict["hypothesis_id"]
    planned = verdict["verdict"]
    names = (
        plan.robustness[hid]["timing_unconfirmed"]
        if planned == "supported"
        else _timing_columns_moving(plan, verdict, forks)
    )
    columns = ", ".join(names)
    reason = (
        f"The timing of {columns} is not confirmed; the comparison set that moves it into or out "
        f"of the planned set reaches another verdict, so the planned verdict {planned} stands and "
        f"its claim is withheld as {word}."
    )
    table = _hypotheses(plan)[hid].get("interpretation") or []
    row = next((r for r in table if r["verdict"] == word), {})
    step = row.get("next_step", "collect_more_data")
    index = verdict.get("row")
    planned_step = (table[index] if index is not None else {}).get("next_step")
    # the wording of the other notes, which the report reads as "gives <step>; ... changes it to
    # <step>: <reason>" and ends with its own full stop
    because = reason[0].lower() + reason[1:].rstrip(".")
    verdict.update(
        timing_withheld=word,
        timing_withheld_reason=reason,
        next_step_note=(
            f"the table of the hypothesis gives {planned_step or verdict.get('next_step')}; the "
            f"unconfirmed timing changes it to {step}: {because}"
        ),
        next_step=step,
    )
    return True


def _on_another_scale(
    plan: AnalysisPlan, hypothesis: Mapping[str, Any], result: Mapping[str, Any]
) -> bool:
    """True for a fork whose number cannot be held against the margin of its main program: it
    has another metric, or it changes the exposure, the outcome or how either is transformed."""
    forks = (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []
    fork = next(
        (
            f["program"]
            for f in forks
            if (f.get("program") or {}).get("experiment_id") == result["experiment_id"]
        ),
        None,
    )
    if fork is None:
        return False
    main = hypothesis["program"]
    metric = hypothesis["decision_rule"].get("metric")
    return (
        (bool(metric) and result["estimate"]["metric"] != metric)
        or fork["exposure"] != main["exposure"]
        or fork["outcome"] != main["outcome"]
        or _scale_transforms(fork, main) != _scale_transforms(main, main)
    )


def _scale_transforms(program: Mapping[str, Any], main: Mapping[str, Any]) -> list[Any]:
    """The transforms of ``program`` that write the exposure or the outcome of ``main``."""
    columns = {*main["exposure"], *main["outcome"]}
    return [
        t
        for t in program.get("transforms") or []
        if (t.get("into") in columns) or (not t.get("into") and columns & set(t["variables"]))
    ]


def _disagrees(fork: Mapping[str, Any], main_verdict: str) -> bool:
    """Whether a computed fork reaches another conclusion. On the scale of the main program, a fork
    disagrees only when its verdict places the effect elsewhere against the margin: ``trivial``
    and ``equivalent`` both say the effect is smaller than the margin, so they agree. A fork on
    another scale has no margin, so it can only say that an effect has the predicted sign, the
    opposite sign or is not shown; it is compared with its main program on that alone."""
    if not fork.get("own_scale"):
        return not same_margin_claim(fork["verdict"], main_verdict)
    main_says = _WITHOUT_MARGIN.get(main_verdict, main_verdict)
    says = _WITHOUT_MARGIN.get(fork["verdict"], fork["verdict"])
    if main_says == _AN_EFFECT:  # a real effect inside the margin: its sign is not in the verdict
        return says == _NOT_SHOWN
    return says != main_says


def main_adjustment(verdict: Mapping[str, Any]) -> float:
    """The factor that took a main program's p to its adjusted p: 1 for a program without a p."""
    p, adjusted = verdict.get("p"), verdict.get("p_adjusted")
    if not p or adjusted is None:
        return 1.0
    return max(1.0, adjusted / p)


#: Diagnostics the estimate already allows for: the linear families use robust (HC3 or clustered)
#: standard errors, so unequal variance does not bias the interval. They are reported and cost no
#: grade point.
REPORTED_ONLY = frozenset({"heteroscedasticity"})


def bad_diagnostics(result: Mapping[str, Any] | None) -> list[str]:
    """The checks of a result that are bad and that its estimate does not already allow for."""
    return [
        d["check"]
        for d in (result or {}).get("diagnostics") or []
        if d.get("bad") and d.get("check") not in REPORTED_ONLY
    ]


#: The confidence of the binomial interval that the permutation p must lie outside of.
_PERMUTATION_CONFIDENCE = 0.95


def _permutation_disagrees(main_result: Mapping[str, Any] | None, alpha: float) -> bool:
    """Whether the permutation p and the model p reach different sides of alpha with the
    permutation's Monte Carlo error counted. The permutation p comes from ``m`` draws, so the
    chance that a draw is as extreme as the observed fit is only known to the exact binomial
    (Clopper-Pearson) interval of the draws that were. The two disagree only when that whole
    interval lies on the other side of alpha from the model p. A permutation p that fell on the
    other side by one or two draws is noise: at a true permutation p of 0.04 and 100 draws it
    lands above 0.05 in about a third of the runs. ``permutation_floor`` gives the draws asked
    for and ``permutation_failed`` the draws that did not fit; without the floor there is no
    count of draws and no comparison."""
    result = main_result or {}
    estimate = result.get("estimate")
    permutation_p = result.get("permutation_p")
    floor = result.get("permutation_floor")
    if estimate is None or permutation_p is None or floor is None or floor >= alpha:
        return False
    draws = round(1 / floor) - 1 - int(result.get("permutation_failed") or 0)
    if draws < 1:
        return False
    as_extreme = min(max(round(permutation_p * (draws + 1)) - 1, 0), draws)
    tail = (1 - _PERMUTATION_CONFIDENCE) / 2
    lower = 0.0 if as_extreme == 0 else float(beta.ppf(tail, as_extreme, draws - as_extreme + 1))
    upper = 1.0
    if as_extreme < draws:
        upper = float(beta.ppf(1 - tail, as_extreme + 1, draws - as_extreme))
    if estimate["p_value"] < alpha:
        return lower > alpha
    return upper < alpha


def flags(
    hypothesis_id: str,
    main_verdict: str,
    main_result: Mapping[str, Any] | None,
    forks: Sequence[Mapping[str, Any]],
    negative_control: Mapping[str, Any] | None,
    alpha: float,
) -> list[str]:
    """The flags of one hypothesis. ``forks`` are verdicts from ``fork_verdict`` and
    ``negative_control`` is the control program's result; entries of another hypothesis are
    ignored. A flag never changes the verdict. ``not_robust`` is raised by a fork whose verdict
    places the effect elsewhere against the margin than the main verdict, not by a fork that only
    names the same place with another word (``trivial`` against ``equivalent``). A comparison
    fork (a set of covariates that code adds, or any fork with another set of covariates than its
    main program) raises no ``not_robust``;
    ``depends_on_adjustment`` reads it. A fork that was not
    computed is no evidence either way, so it does not raise ``not_robust``. The permutation p
    cannot be below the result's ``permutation_floor``; when that is not below alpha, the two p
    values cannot be compared and ``permutation_disagrees`` is not raised."""
    raised: list[str] = []
    if any(
        f["hypothesis_id"] == hypothesis_id
        and not f.get(COMPARISON)
        and f["verdict"] != "not_computed"
        and _disagrees(f, main_verdict)
        for f in forks
    ):
        raised.append("not_robust")
    if bad_diagnostics(main_result):
        raised.append("bad_diagnostic")
    control = (negative_control or {}).get("estimate")
    if (
        negative_control is not None
        and negative_control.get("hypothesis_id") == hypothesis_id
        and control is not None
        and control["p_value"] < alpha
    ):
        raised.append("negative_control_associated")
    if _permutation_disagrees(main_result, alpha):
        raised.append("permutation_disagrees")
    if (main_result or {}).get("fallback") is not None:
        raised.append("fallback_used")
    return raised


def next_step_after_flags(verdict: dict[str, Any]) -> None:
    """Change ``next_step`` of a main verdict whose flags say that the paper is not the next step.

    Only a ``write_paper`` step changes: the first flag of ``_FLAG_NEXT_STEP`` that the verdict
    carries sets the step, and ``next_step_note`` keeps the table's step and the reason. The
    verdict, the flags and the grade do not change, and the run still ends."""
    if verdict.get("next_step") != "write_paper":
        return
    for flag, step, why in _FLAG_NEXT_STEP:
        if flag in (verdict.get("flags") or []):
            verdict["next_step_note"] = (
                f"the table of the hypothesis gives write_paper; the flag {flag} changes it to "
                f"{step}: {why}"
            )
            verdict["next_step"] = step
            return


def next_step_after_failed_musts(verdict: dict[str, Any], failed: Sequence[FailedMust]) -> None:
    """Change ``next_step`` of a main verdict when a requirement of an earlier stage failed.

    Only a ``write_paper`` step changes, to the step that can meet the first failed requirement
    (``FailedMust.next_step``): a step that the flags already changed stays. ``next_step_note``
    names the kinds that failed and why the step meets the first. The verdict word, the statement
    and the gate do not change, and the run still ends."""
    if not failed or verdict.get("next_step") != "write_paper":
        return
    kinds = ", ".join(must.kind for must in failed)
    step, why = failed[0].next_step()
    verdict["next_step_note"] = (
        f"the table of the hypothesis gives write_paper; the failed requirement {kinds} changes "
        f"it to {step}: the claim rests on a requirement of an earlier stage that was not met, "
        f"and {why}"
    )
    verdict["next_step"] = step
