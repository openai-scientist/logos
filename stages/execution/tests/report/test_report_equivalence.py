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
