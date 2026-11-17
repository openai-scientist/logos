"""Equivalence is a test of its own: two one-sided tests, adjusted over the family by Holm."""

import copy

import numpy as np
import pytest
from logos_contract.handoff import AnalysisPlan
from scipy import stats

from logos_execution.report.judge import judge
from tests.report import support as s

ALPHA = 0.05
MARGIN = 0.1


def _table(statement: str, supported: dict, trivial: dict, equivalent: dict) -> list[dict]:
    def row(verdict, condition, next_step="write_paper"):
        return {
            "verdict": verdict,
            "condition": condition,
            "statement": statement,
            "next_step": next_step,
        }

    return [
        row("supported", supported),
        row("trivial", trivial),
        row("contradicted", {"p_below_adjusted_alpha": True, "sign": "opposite"}),
        row("equivalent", equivalent),
        row("inconclusive", {"otherwise": True}, "collect_more_data"),
        row("not_computed", {"estimate_available": False}, "revise_plan"),
    ]


#: The table a directional hypothesis gets from the design stage.
TOST_TABLE = _table(
    "The statement.",
    {"p_below_adjusted_alpha": True, "sign": "predicted", "tost_p_below_adjusted_alpha": False},
    {"p_below_adjusted_alpha": True, "tost_p_below_adjusted_alpha": True},
    {"p_below_adjusted_alpha": False, "tost_p_below_adjusted_alpha": True},
)
#: The table of a plan locked before the equivalence test existed.
INTERVAL_TABLE = _table(
    "The statement.",
    {"p_below_adjusted_alpha": True, "sign": "predicted", "interval_within_sesoi": False},
    {"p_below_adjusted_alpha": True, "interval_within_sesoi": True},
    {"p_below_adjusted_alpha": False, "equivalence_interval_within_sesoi": True},
)


def _no_effect(verdict_row: dict) -> list[dict]:
    """A table for a hypothesis that predicts no effect beyond the margin."""
    return [
        {**verdict_row, "verdict": "supported", "next_step": "write_paper"},
        {
            "verdict": "contradicted",
            "condition": {"equivalence_interval_outside_sesoi": True},
            "statement": "The statement.",
            "next_step": "write_paper",
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": "The statement.",
            "next_step": "collect_more_data",
        },
        {
            "verdict": "not_computed",
            "condition": {"estimate_available": False},
            "statement": "The statement.",
            "next_step": "revise_plan",
        },
    ]


def _plan(count: int, table: list[dict], direction: str = "> 0") -> AnalysisPlan:
    raw = s.plan_json()
    template = raw["hypotheses"][0]
    hypotheses = []
    for number in range(1, count + 1):
        hypothesis = copy.deepcopy(template)
        hypothesis["id"] = f"H{number}"
        hypothesis["program"]["experiment_id"] = f"H{number}-main"
        hypothesis["program"]["hypothesis_ids"] = [f"H{number}"]
        hypothesis["decision_rule"].update(sesoi=MARGIN, alpha=ALPHA, direction=direction)
        hypothesis["interpretation"] = copy.deepcopy(table)
        hypotheses.append(hypothesis)
    raw["hypotheses"] = hypotheses
    raw["family_structure"]["order"] = [h["id"] for h in hypotheses]
    raw["family_structure"]["primary"] = "H1"
    raw["robustness"] = {}
    return AnalysisPlan.model_validate(raw)


def _estimate(value: float, se: float, df: float | None = None) -> dict:
    """A result of a family whose interval is value +/- quantile * se, as the registry builds it."""
    if df is None:
        q95, q90 = stats.norm.ppf(0.975), stats.norm.ppf(0.95)
        p_value = float(2 * stats.norm.sf(abs(value / se)))
    else:
        q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
        p_value = float(2 * stats.t.sf(abs(value / se), df))
    body = s.estimate(
        value,
        value - q95 * se,
        value + q95 * se,
        p_value,
        low90=value - q90 * se,
        high90=value + q90 * se,
    )
    return {**body, "se": se, "df": df}


def _results(plan: AnalysisPlan, estimates: list[dict]) -> dict:
    return {
        h["program"]["experiment_id"]: s.result(h["program"]["experiment_id"], h["id"], e)
        for h, e in zip(plan.hypotheses, estimates, strict=True)
    }


def _verdict_of(plan: AnalysisPlan, estimates: list[dict]) -> list[str]:
    return [v["verdict"] for v in judge(plan, _results(plan, estimates))]


def test_an_effect_inside_the_margin_whose_90_percent_interval_fits_reads_trivial():
    # The 95% interval [0.0565, 0.1035] crosses the margin; the 90% interval [0.0603, 0.0997] fits.
    plan = _plan(1, TOST_TABLE)
    assert _verdict_of(plan, [_estimate(0.08, 0.012)]) == ["trivial"]
    assert _verdict_of(plan, [_estimate(0.08, 0.0125)]) == ["supported"]


def test_a_result_without_a_standard_error_reads_its_90_percent_interval_alone():
    plan = _plan(1, TOST_TABLE)
    bare = {k: v for k, v in _estimate(0.08, 0.012).items() if k not in ("se", "df")}
    assert _verdict_of(plan, [bare]) == ["trivial"]
    wide = {k: v for k, v in _estimate(0.08, 0.0125).items() if k not in ("se", "df")}
    assert _verdict_of(plan, [wide]) == ["supported"]


def test_a_plan_locked_with_the_old_table_keeps_its_reading():
    plan = _plan(1, INTERVAL_TABLE)
    # The old table reads the 95% interval, which crosses the margin: supported, as it was locked.
    assert _verdict_of(plan, [_estimate(0.08, 0.012)]) == ["supported"]


def test_the_equivalence_p_value_is_adjusted_over_the_hypotheses_with_a_margin():
    plan = _plan(2, TOST_TABLE)
    # Alone, the equivalence p value of the first is .0478, below .05. In a family of two its
    # Holm level is .025, so it no longer shows equivalence.
    near = _estimate(0.08, 0.012)
    assert _verdict_of(_plan(1, TOST_TABLE), [near]) == ["trivial"]
    assert _verdict_of(plan, [near, _estimate(0.0, 0.2)]) == ["supported", "inconclusive"]
    # Two strong equivalences both stand.
    strong = _estimate(0.0, 0.03)
    assert _verdict_of(plan, [strong, strong]) == ["equivalent", "equivalent"]


def test_an_effect_beyond_the_margin_is_adjusted_over_the_family_with_the_other_tests():
    # 0.1376 with standard error 0.02 lies beyond the margin with a one-sided p of .030: alone it
    # contradicts no effect; in a family of two its level is .025, so it no longer does.
    beyond = _estimate(0.1376, 0.02)
    assert _verdict_of(_plan(1, NO_EFFECT_TOST, "≈ 0"), [beyond]) == ["contradicted"]
    two = _plan(2, NO_EFFECT_TOST, "≈ 0")
    assert _verdict_of(two, [beyond, _estimate(0.0, 0.2)]) == ["inconclusive", "inconclusive"]
    # Positive control: far beyond the margin it stands in the family too.
    far = _estimate(0.2, 0.02)
    assert _verdict_of(two, [far, _estimate(0.0, 0.2)]) == ["contradicted", "inconclusive"]


def test_a_hypothesis_whose_every_test_rejects_frees_its_share_of_the_level():
    # The first is clearly trivial: it differs from zero and lies inside the margin, so it holds
    # no null that can still be true, and the second meets the level of a family of one.
    near = _estimate(0.08, 0.012)  # equivalence p .0478: trivial alone, not at half the level
    trivial = _estimate(0.05, 0.005)
    assert _verdict_of(_plan(2, TOST_TABLE), [trivial, near]) == ["trivial", "trivial"]
    # Positive control: an effect far beyond the margin still holds its inside null, which cannot
    # be rejected, so the second stays at half the level.
    clear = _estimate(0.5, 0.01)
    assert _verdict_of(_plan(2, TOST_TABLE), [clear, near]) == ["supported", "supported"]


def _family_error(count: int, table: list[dict], draws: int = 2400, direction="> 0") -> float:
    """The share of draws in which at least one hypothesis, each with its true effect at the
    margin, is declared equivalent: ``supported`` for a no-effect hypothesis, ``trivial`` or
    ``equivalent`` for a directional one."""
    plan = _plan(count, table, direction)
    claims = {"supported"} if direction == "≈ 0" else {"trivial", "equivalent"}
    rng = np.random.default_rng(20261104 + count)
    se = 0.04
    wrong = 0
    draws //= count
    for _ in range(draws):
        noise = rng.standard_normal(count)
        estimates = [_estimate(float(MARGIN + se * z), se, df=200) for z in noise]
        wrong += bool(claims & set(_verdict_of(plan, estimates)))
    return wrong / draws


NO_EFFECT_TOST = _no_effect(
    {"condition": {"tost_p_below_adjusted_alpha": True}, "statement": "The statement."}
)
NO_EFFECT_INTERVAL = _no_effect(
    {"condition": {"equivalence_interval_within_sesoi": True}, "statement": "The statement."}
)


@pytest.mark.parametrize("count", [1, 2, 4, 8])
@pytest.mark.parametrize("direction", ["≈ 0", "> 0"])
def test_the_family_error_of_equivalence_stays_at_alpha(count, direction):
    table = NO_EFFECT_TOST if direction == "≈ 0" else TOST_TABLE
    assert _family_error(count, table, direction=direction) <= ALPHA + 0.02


def test_the_family_error_test_finds_the_unadjusted_error_when_it_is_there():
    # Positive control: the table that reads the interval at alpha with no adjustment fails the
    # same bound at four hypotheses, so the bound above can fail.
    assert _family_error(4, NO_EFFECT_INTERVAL, direction="≈ 0") > 0.10


def _two_family_verdicts(plan: AnalysisPlan, results: dict) -> list[str]:
    """The rule the judge had before one family: Holm over the p values against no effect, a
    second Holm over the equivalence p values, and the 90% interval unadjusted for an effect
    beyond the margin."""
    from logos_analysis.multiplicity import holm
    from logos_analysis.verdict import facts, row_index, tost_p_value

    estimates = [results[h["program"]["experiment_id"]]["estimate"] for h in plan.hypotheses]
    rules = [h["decision_rule"] for h in plan.hypotheses]
    p_adjusted = holm([e["p_value"] for e in estimates])
    tost = holm([tost_p_value(e, r) for e, r in zip(estimates, rules, strict=True)])
    verdicts = []
    for h, e, p, t in zip(plan.hypotheses, estimates, p_adjusted, tost, strict=True):
        table = h["interpretation"]
        verdicts.append(table[row_index(table, facts(e, h["decision_rule"], p < ALPHA, t < ALPHA))])
    return [row["verdict"] for row in verdicts]


#: A true effect just inside the margin.
JUST_INSIDE = 0.999 * MARGIN

#: Per table, two true effects that make the two kinds of claim false, and the verdicts that are
#: false at each. A directional hypothesis at zero has no effect to support, contradict or call
#: trivial, and one at the margin is not inside it. A hypothesis of no effect just inside the
#: margin does not lie at or beyond it, and one at the margin does not lie inside it.
MIXED = {
    "> 0": {
        0.0: {"supported", "contradicted", "trivial"},
        MARGIN: {"trivial", "equivalent", "contradicted"},
    },
    "≈ 0": {JUST_INSIDE: {"contradicted"}, MARGIN: {"supported"}},
}


def _mixed_family_error(direction: str, rule, draws: int = 2000) -> float:
    """The share of draws in which any of four hypotheses gets a false verdict, two at each true
    effect of ``MIXED``, each estimated far more precisely than the margin. The tests that are
    not true reject at once, so the true ones of both kinds meet at the full level: the worst
    case of a plan that mixes claims of an effect and claims about the margin."""
    table = NO_EFFECT_TOST if direction == "≈ 0" else TOST_TABLE
    plan = _plan(4, table, direction)
    first, second = MIXED[direction]
    truths = [first, first, second, second]
    false = [MIXED[direction][t] for t in truths]
    rng = np.random.default_rng(20261117)
    se = MARGIN / 6
    wrong = 0
    for _ in range(draws):
        noise = rng.standard_normal(4)
        estimates = [
            _estimate(float(t + se * z), se, df=200) for t, z in zip(truths, noise, strict=True)
        ]
        verdicts = rule(plan, _results(plan, estimates))
        wrong += any(v in f for v, f in zip(verdicts, false, strict=True))
    return wrong / draws


def _one_family_verdicts(plan: AnalysisPlan, results: dict) -> list[str]:
    return [v["verdict"] for v in judge(plan, results)]


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["> 0", "≈ 0"])
def test_a_plan_that_mixes_both_kinds_of_claim_holds_the_familywise_error_at_alpha(direction):
    assert _mixed_family_error(direction, _one_family_verdicts) <= ALPHA + 0.015


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["> 0", "≈ 0"])
def test_the_family_error_test_finds_two_families_each_held_at_alpha(direction):
    # Positive control: the rule with a Holm family per kind of test, and the 90% interval
    # unadjusted for an effect beyond the margin, makes a false claim in about 1 - 0.95 ** 2 =
    # 0.0975 of the same draws for the directional plan (0.0925 here) and more for the plan of no
    # effect, whose beyond claims are not adjusted at all (0.121 here), so the bound can fail.
    assert _mixed_family_error(direction, _two_family_verdicts) > 0.08


def test_the_shared_verdict_rule_gives_the_verdict_of_the_judge_for_a_family_of_one():
    from logos_analysis.verdict import verdict_at_alpha

    plan = _plan(1, TOST_TABLE)
    rule = plan.hypotheses[0]["decision_rule"]
    cases = {
        "supported": _estimate(0.3, 0.05),
        "trivial": _estimate(0.08, 0.012),
        "contradicted": _estimate(-0.3, 0.05),
        "equivalent": _estimate(0.0, 0.03),
        "inconclusive": _estimate(0.0, 0.2),
    }
    for verdict, estimate in cases.items():
        assert _verdict_of(plan, [estimate]) == [verdict]
        assert verdict_at_alpha(estimate, TOST_TABLE, rule) == verdict
