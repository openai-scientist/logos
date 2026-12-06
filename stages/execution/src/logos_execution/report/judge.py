"""The verdict of each hypothesis, by the locked interpretation table and fixed rules.

Every function is pure: it reads the plan and the result dicts and computes no statistic except
the family adjustment and the margin p values. The wording and the next step of a verdict come
from the table row that holds; code only decides which row that is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from logos_analysis import verdict as shared
from logos_analysis.finding import claim_inputs as finding_inputs
from logos_analysis.multiplicity import holm_by_group
from logos_analysis.registry.core import CI_LEVEL
from logos_analysis.verdict import (
    UNCONFIRMED_SET,
    direction_of,
    facts,
    judge_claim,
    margin_place,
    outside_p_value,
    row_index,
    ruled_out_p_value,
    same_margin_claim,
    tost_p_value,
)
from logos_contract.artifacts import claim_id
from logos_contract.handoff import AnalysisPlan
from logos_tables.power import normal_power
from scipy.stats import beta

from logos_execution.report.claims import FailedMust
from logos_execution.report.flags import NEXT_STEP_FLAGS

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
#: hold. It bears on the claim and still never changes the verdict. A fork whose estimate moves
#: but whose verdict leaves the effect where the planned set places it makes the same claim: the
#: move is stated in words and costs nothing (GRADE judges inconsistency against the decision
#: threshold, not against the width of an interval: Hultcrantz et al. 2017). With many rows any
#: covariate that matters moves the point out of a narrow interval, so the point alone would
#: measure the sample size, not whether the answer depends on the adjustment.
ADJUSTMENT_FLIPS = "adjustment_flips"

#: Where a verdict word places the effect against the margin (``same_margin_claim``), where an
#: interval does (``margin_place``) and the claim a verdict allows with its next step
#: (``judge_claim``) are the rules the experiment design stage applies before the lock to state
#: the foreseen claim of the plan; they live in ``logos_analysis.verdict``.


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


def unjudged(plan: AnalysisPlan) -> dict[str, str]:
    """The hypotheses the judge cannot read, each with the reason. A hypothesis is judged by its
    test level and its interpretation table, so it needs both. The lock is valid, so the results
    still open; such a hypothesis keeps its numbers and gets no verdict."""
    found = {}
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
            found[h["id"]] = f"the plan has no {' and no '.join(missing)}"
    return found


def _not_judged(
    hypothesis: Mapping[str, Any],
    experiment_id: str,
    result: Mapping[str, Any] | None,
    why: str,
    p_adjusted: float | None,
) -> dict[str, Any]:
    """The verdict of a hypothesis the judge cannot read: no verdict word beyond ``inconclusive``,
    the reason stated and the number kept. The alpha is never made up."""
    estimate = (result or {}).get("estimate")
    return {
        "hypothesis_id": hypothesis["id"],
        "experiment_id": experiment_id,
        "claim_key": hypothesis["claim_key"],
        "claim_id": _claim_id(hypothesis),
        "verdict": "inconclusive",
        "statement": f"Not judged: {why}.",
        "unresolved": [],
        "next_step": None,
        "row": None,
        "p": estimate["p_value"] if estimate is not None else None,
        "p_adjusted": p_adjusted if estimate is not None else None,
        "alpha": (hypothesis.get("decision_rule") or {}).get("alpha"),
        "gate": "none",
        "reason": f"not judged: {why}",
        "not_judged": True,
    }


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
    ruled_out_below: bool | None = None,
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
        index = row_index(
            table, facts(estimate, rule, p_below, tost_below, outside_below, ruled_out_below)
        )
        verdict = table[index]["verdict"] if index is not None else "inconclusive"
        if index is None:
            reason = f"{reason}; no row of the interpretation table holds"
    row = table[index] if index is not None else {}
    if row.get("statement"):
        statement, unresolved = _fill(row["statement"], hypothesis["id"], estimate, rule)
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
#: zero (with its sign), it lies inside the margin, it lies outside the margin, it falls short of
#: the margin on the predicted side.
DIFFERS, INSIDE, OUTSIDE, SHORT = "differs", "inside", "outside", "short"
#: The fact of a table row each margin test decides; a hypothesis whose table names no such fact
#: makes no claim with that test, so the test is not in the family.
_FACT_OF = {
    INSIDE: "tost_p_below_adjusted_alpha",
    OUTSIDE: "equivalence_interval_outside_sesoi",
    SHORT: "predicted_size_ruled_out",
}


def _group_of(hid: str, claim: str) -> str:
    """The group of exclusive nulls a test belongs to. The null of the short test (an effect of
    the margin or more on the predicted side) holds together with the null of the inside test (an
    effect beyond the margin on either side), so it is a group of its own and the step-down counts
    it as one more claim that can be false."""
    return f"{hid}/{claim}" if claim == SHORT else hid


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
        margin_p = {
            INSIDE: tost_p_value(estimate, rule),
            OUTSIDE: outside_p_value(estimate, rule),
            SHORT: ruled_out_p_value(estimate, rule),
        }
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
    Goeman, Solari and Stijnen 2010). The test that the effect reaches the margin on the predicted
    side, whose rejection says the predicted size is ruled out, shares its null with the inside
    test, so it stands as a group of its own (``_group_of``). Holm's step-down then divides the
    level by the number of hypotheses that still hold a test not yet rejected (``holm_by_group``,
    Shaffer 1986): when the first true claim-null is rejected, every hypothesis holding one is
    still open, so the chance of any false claim across the family stays at alpha. The test
    against no effect of a table of no effect makes no claim, so it may be true with its inside
    null without breaking this. A wrong sign after a true rejection of no effect is the
    directional error of Holm's procedure, held at alpha for independent tests (Shaffer 1980) and
    not proven under every dependence. The first step divides by the number of hypotheses, as Holm
    does. No verdict depends on the order of the family; the primary only carries the gate label
    ``primary`` and is reported first, every other hypothesis ``open``. A hypothesis without a p
    keeps its place with p = 1.
    """
    structure = plan.family_structure
    order = list(structure["order"])
    primary = structure["primary"]
    hypotheses = _hypotheses(plan)

    def result_of(hid: str) -> Mapping[str, Any] | None:
        return results.get(hypotheses[hid]["program"]["experiment_id"])

    tests = family_tests(plan, results)
    adjusted = dict(
        zip(
            tests,
            holm_by_group(list(tests.values()), [_group_of(hid, claim) for hid, claim in tests]),
            strict=True,
        )
    )
    reason = HOLM.format(n=len(order))

    def below(hid: str, claim: str) -> bool | None:
        found = adjusted.get((hid, claim))
        return None if found is None else found < hypotheses[hid]["decision_rule"]["alpha"]

    verdicts: dict[str, dict[str, Any]] = {}
    unread = unjudged(plan)
    for hid in order:
        has_p = (result_of(hid) or {}).get("estimate") is not None
        p_adj = adjusted[(hid, DIFFERS)] if has_p else None
        if hid in unread:
            verdicts[hid] = _not_judged(
                hypotheses[hid],
                hypotheses[hid]["program"]["experiment_id"],
                result_of(hid),
                unread[hid],
                p_adj,
            )
            verdicts[hid]["gate"] = "primary" if hid == primary else "open"
            continue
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
            ruled_out_below=below(hid, SHORT),
            unreadable=(
                metric_mismatch(estimate, hypotheses[hid]["decision_rule"])
                or untrusted_model(result_of(hid))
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
    for verdict in verdicts:
        hid = verdict["hypothesis_id"]
        rule = hypotheses[hid]["decision_rule"]
        if verdict.get("not_judged"):
            continue
        planned = ((diagnosed.get(hid) or {}).get("power") or {}).get("value")
        se = ((results.get(verdict["experiment_id"]) or {}).get("estimate") or {}).get("se")
        if rule.get("direction") == "≈ 0" or rule.get("sesoi") is None or not se:
            continue
        alpha = (diagnosed.get(hid) or {}).get("alpha") or rule["alpha"]
        reach = normal_power(abs(rule["sesoi"]) / se, alpha)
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
        if (
            rule.get("sesoi") is None
            or verdict["verdict"] == "not_computed"
            or verdict.get("not_judged")
        ):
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
    if why := unjudged(plan).get(hypothesis["id"]):
        return _not_judged(hypothesis, result["experiment_id"], result, why, None)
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
        ruled_out_below=_margin_below(
            ruled_out_p_value, estimate, hypothesis, own_scale, adjustment
        ),
    )
    if _is_comparison(plan, result):
        verdict[COMPARISON] = True
        if verdict["verdict"] == "not_computed":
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


#: What a fork is for, sealed in the plan at the lock (``purpose``): ``reported_only`` shows how the
#: estimate moves and never bears on the claim; ``adjustment_comparison`` is another adjustment
#: set, whose different answer costs a point; ``robustness_check`` varies an analysis choice, whose
#: different answer raises ``not_robust``; ``rival_test`` tells a rival explanation from the
#: hypothesis and is read beside that rival, never against the claim.
FORK_REPORTED_ONLY = "reported_only"
ADJUSTMENT_COMPARISON = "adjustment_comparison"
ROBUSTNESS_CHECK = "robustness_check"
RIVAL_TEST = "rival_test"
PURPOSES = (FORK_REPORTED_ONLY, ADJUSTMENT_COMPARISON, ROBUSTNESS_CHECK, RIVAL_TEST)


def fork_purpose(fork: Mapping[str, Any], main_covariates: Sequence[str]) -> str:
    """What ``fork`` is for: the purpose sealed with the plan. A plan sealed without one reads by
    its shape: another adjustment set is a comparison, anything else a check of an analysis
    choice."""
    if fork.get("purpose") in PURPOSES:
        return fork["purpose"]
    covariates = set((fork.get("program") or {}).get("covariates") or [])
    if fork.get(COMPARISON) or covariates != set(main_covariates):
        return ADJUSTMENT_COMPARISON
    return ROBUSTNESS_CHECK


def fork_purposes(plan: AnalysisPlan, hid: str) -> list[tuple[Mapping[str, Any], str]]:
    """The forks of ``hid`` in plan order, each with its purpose."""
    main = (_hypotheses(plan).get(hid) or {}).get("program") or {}
    return [
        (f, fork_purpose(f, main.get("covariates") or []))
        for f in (plan.robustness.get(hid) or {}).get("forks") or []
    ]


def forks_crossing_zero(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """The sentences of the robustness forks of a hypothesis whose interval holds zero while the
    interval of its main result does not. A fork sealed ``reported_only`` is left out: it shows
    what the planned set removes and never bears on the claim. So is an adjustment comparison (a
    fork that moves a column of unconfirmed timing, or another set): a result that changes with
    the adjustment is ``adjustment_dependent`` or ``adjustment_flips``, never fragile, as
    ``_is_comparison`` reads it."""
    main = _hypotheses(plan)[hid]["program"]["experiment_id"]
    base = (results.get(main) or {}).get("estimate") or {}
    if base.get("ci_low") is None or base.get("ci_high") is None:
        return []
    if base["ci_low"] <= 0 <= base["ci_high"]:
        return []
    found: list[str] = []
    for fork, purpose in fork_purposes(plan, hid):
        own = (results.get(fork["program"]["experiment_id"]) or {}).get("estimate") or {}
        low, high = own.get("ci_low"), own.get("ci_high")
        if purpose != ROBUSTNESS_CHECK or low is None or high is None:
            continue
        if low <= 0 <= high:
            found.append(
                f"the fork {fork['name']} has an interval [{low:.3g}, {high:.3g}] that holds "
                "zero, which the main interval does not"
            )
    return found


def _is_comparison(plan: AnalysisPlan, result: Mapping[str, Any]) -> bool:
    """Whether a fork is read as an adjustment comparison or as a report (its sealed purpose is
    not ``robustness_check``). An answer that changes with the adjustment set shows that the
    result depends on the adjustment, which ``adjustment_dependent`` reports; it is not a fragile
    analysis choice, so such a fork never raises ``not_robust``."""
    return any(
        f["program"]["experiment_id"] == result["experiment_id"] and purpose != ROBUSTNESS_CHECK
        for f, purpose in fork_purposes(plan, result["hypothesis_id"])
    )


def _results_of(
    plan: AnalysisPlan,
    hid: str,
    results: Mapping[str, Mapping[str, Any]],
    purposes: tuple[str, ...],
) -> list[tuple[str, Mapping[str, Any]]]:
    return [
        (f["name"], results[f["program"]["experiment_id"]])
        for f, purpose in fork_purposes(plan, hid)
        if purpose in purposes and f["program"]["experiment_id"] in results
    ]


def adjustment_comparisons(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The forks of ``hid`` that have a result and compare adjustment sets or only report, as
    (name, result) in plan order; ``adjustment_dependent`` reads them."""
    return _results_of(plan, hid, results, (FORK_REPORTED_ONLY, ADJUSTMENT_COMPARISON))


def _claim_comparisons(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The forks of ``hid`` whose sealed purpose is ``adjustment_comparison`` and that have a
    result: the only ones that can cost a point for another answer. A ``reported_only`` fork never
    bears on the claim."""
    return _results_of(plan, hid, results, (ADJUSTMENT_COMPARISON,))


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


def _place_words(place: frozenset[str], sesoi: float | None) -> str:
    """A place in words: above, below, inside or across the margin (or zero)."""
    what = f"the margin of {sesoi:.4g}" if sesoi else "zero"
    if place == {shared.ABOVE}:
        return f"above {what}"
    if place == {shared.BELOW}:
        return f"below minus {what}" if sesoi else "below zero"
    if place == {shared.INSIDE}:
        return f"inside {what}"
    return f"across {what}"


#: The flag for a result whose interval places the effect elsewhere against the margin on the scale
#: the researcher stated the margin in than on the scale the test reads. Code converted the margin
#: (percentage points on the share of an event into a log odds ratio at the share), so the verdict
#: word rests on the conversion; the flag bears on the claim, the headline says both places and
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
        f"and it lies {_place_words(stated, other['margin'])} points."
    )


def _compared(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> tuple[Mapping[str, Any], Mapping[str, Any], list[tuple[str, Mapping[str, Any], bool]]] | None:
    """The program and the estimate of the planned set of ``hid``, and each comparison fork that
    can cost a point (every one but ``no_adjustment`` and ``wide_adjustment``) that computed,
    with its estimate and whether its number can be held against the margin (False on another
    scale, where only zero is read); None without a planned estimate."""
    hypothesis = next((h for h in plan.hypotheses if h["id"] == hid), None)
    main = (results.get(hypothesis["program"]["experiment_id"]) if hypothesis else None) or {}
    if hypothesis is None or main.get("estimate") is None:
        return None
    found = [
        (name, result["estimate"], not _on_another_scale(plan, hypothesis, result))
        for name, result in _claim_comparisons(plan, hid, results)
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
    their covariates, estimates, intervals and places. None when every comparison leaves the claim
    where it was. The ``no_adjustment`` fork is left out: it shows the confounding the planned set
    removes. Every number comes from the results."""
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
    return " ".join(parts)


def adjustment_move_note(
    plan: AnalysisPlan, hid: str, results: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The sentence for a hypothesis whose comparison fork moves the estimate out of the planned
    interval (``depends_on_adjustment``) but leaves the effect where the planned set places it:
    both estimates and where the effect stays. None when no fork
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
    return " ".join(parts)


def verdict_moves(main_verdict: str, comparisons: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a comparison fork that computed places the effect elsewhere against the margin than
    the planned set: beyond it on the predicted side, beyond it on the other side, inside it, or
    across it. ``trivial`` and ``equivalent`` both place the effect inside the margin, so they
    agree. A comparison on another scale is read by its sign alone, as ``_disagrees`` does."""
    return any(c["verdict"] != "not_computed" and _disagrees(c, main_verdict) for c in comparisons)


#: The kind of the comparison fork that adds every unconfirmed impact column to the planned set (see
#: the experiment design stage); ``UNCONFIRMED_COLUMN`` is the kind of one that moves one column.
UNCONFIRMED_TIMING = UNCONFIRMED_SET


def claim_inputs(
    plan: AnalysisPlan,
    verdict: Mapping[str, Any],
    forks: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """What ``logos_analysis.verdict.judge_claim`` reads of the locked plan and the fork verdicts
    for the main verdict ``verdict``: each comparison fork that moves columns of unconfirmed
    timing, with its verdict, the columns it moves (``timing_unconfirmed`` for the fork that adds
    them all, ``column`` for one that moves one) and its change as its premise; the state of each
    column's order (``confirmed`` for a researcher's answer, ``standing`` for the agent's stated
    order, ``open`` otherwise, read from the plan's decision records when it carries them); the
    main program and the exposure the question names; with ``results`` (by program), each
    answer's estimate. One reader with the finding (``logos_analysis.finding.claim_inputs``)."""
    return finding_inputs(
        plan.model_dump(mode="json"),
        verdict["hypothesis_id"],
        verdict["experiment_id"],
        forks,
        plan.decisions,
        results,
    )


def settle_next_step(
    plan: AnalysisPlan,
    verdict: dict[str, Any],
    forks: Sequence[Mapping[str, Any]],
    failed: Sequence[FailedMust],
    *,
    unproven: str | None = None,
    differs: str | None = None,
) -> None:
    """Set ``next_step`` and ``next_step_note`` of a main verdict by the claim function, the one
    decision over the table's step, the flags, the failed requirements of earlier stages and the
    premises the claim turns on (``logos_analysis.verdict.judge_claim``). The verdict word, its
    flags and the gate do not change."""
    flags = verdict.get("flags") or []
    found = judge_claim(
        verdict["verdict"],
        **claim_inputs(plan, verdict, forks),
        unproven=unproven,
        differs=differs,
        planned_step=str(verdict.get("next_step") or ""),
        flag_steps=[s for s in _FLAG_NEXT_STEP if s[0] in flags],
        failed=[(m.kind, *m.next_step()) for m in failed],
    )
    verdict["next_step"] = found["next_step"]
    if note := found.get("next_step_note"):
        verdict["next_step_note"] = note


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
#: standard errors, so unequal variance does not bias the interval. They are reported and bear on
#: no claim.
REPORTED_ONLY = frozenset({"heteroscedasticity"})


def bad_diagnostics(result: Mapping[str, Any] | None) -> list[str]:
    """The checks of a result that are bad and that its estimate does not already allow for."""
    return [
        d["check"]
        for d in (result or {}).get("diagnostics") or []
        if d.get("bad") and d.get("check") not in REPORTED_ONLY
    ]


#: Bad checks that warn and leave the estimate valid: high collinearity widens the interval, which
#: already carries its cost. The flag ``bad_diagnostic`` names them; they change no verdict.
WARNING_ONLY = frozenset({"vif_above_10"})


def untrusted_checks(result: Mapping[str, Any] | None) -> list[str]:
    """The bad checks of a result that make its model untrustworthy: those of ``bad_diagnostics``
    that are not ``WARNING_ONLY``."""
    return [c for c in bad_diagnostics(result) if c not in WARNING_ONLY]


def untrusted_model(result: Mapping[str, Any] | None) -> str | None:
    """Why the decision rule cannot be read on a result whose model a diagnostic shows cannot be
    trusted, naming each check; None when no diagnostic is bad beyond what the estimate allows for
    and what only warns (``untrusted_checks``). The verdict is then ``inconclusive``, never a
    reading of the number."""
    checks = untrusted_checks(result)
    if not checks:
        return None
    return (
        f"the diagnostic {', '.join(checks)} of the model is bad and the estimate does not allow "
        "for it, so the rule is not read on this number"
    )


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
    alpha: float | None,
) -> list[str]:
    """The flags of one hypothesis. ``forks`` are verdicts from ``fork_verdict`` and
    ``negative_control`` is the control program's result; entries of another hypothesis are
    ignored. A flag never changes the verdict. ``not_robust`` is raised by a fork whose verdict
    places the effect elsewhere against the margin than the main verdict, not by a fork that only
    names the same place with another word (``trivial`` against ``equivalent``). Only a fork
    sealed as a ``robustness_check`` raises it: a ``reported_only`` or ``adjustment_comparison``
    fork raises no ``not_robust``, and ``depends_on_adjustment`` reads the comparison. A fork that
    was not computed is no evidence either way, so it does not raise ``not_robust``. The
    permutation p cannot be below the result's ``permutation_floor``; when that is not below
    alpha, the two p values cannot be compared and ``permutation_disagrees`` is not raised."""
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
        and alpha is not None
        and control["p_value"] < alpha
    ):
        raised.append("negative_control_associated")
    if alpha is not None and _permutation_disagrees(main_result, alpha):
        raised.append("permutation_disagrees")
    if (main_result or {}).get("fallback") is not None:
        raised.append("fallback_used")
    return raised
