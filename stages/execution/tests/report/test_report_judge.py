from statistics import NormalDist

import numpy as np
import pytest
from logos_analysis.multiplicity import holm
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import (
    HOLM,
    flags,
    fork_verdict,
    judge,
    main_adjustment,
    realised_power,
)
from tests.report import support as s


@pytest.fixture(autouse=True)
def _fit_snapshot(monkeypatch):
    """The judging of these tests rests on a snapshot with no finding and no limit of a pair."""
    fit = s.snapshot()
    assert not fit.findings and not fit.pair_fitness
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: fit)


def results_with(h1, h2=None, h3=None):
    return {
        "H1-main": s.result("H1-main", "H1", h1),
        "H2-main": s.result("H2-main", "H2", h2),
        "H3-main": s.result("H3-main", "H3", h3),
    }


def by_id(verdicts):
    return {v["hypothesis_id"]: v for v in verdicts}


def test_holm_adjusts_the_primary_and_the_secondaries():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)  # margin 0.05: the interval is not inside it
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert verdicts["H1"]["verdict"] == "supported" and verdicts["H1"]["gate"] == "primary"
    # Holm over p 0.001, 0.03 and 0.04: 3 * 0.001 = 0.003, then 2 * 0.03 = 0.06, then
    # max(0.06, 1 * 0.04).
    assert verdicts["H1"]["p_adjusted"] == pytest.approx(0.003)
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.06)
    assert verdicts["H3"]["p_adjusted"] == pytest.approx(0.06)
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(holm([0.001, 0.03, 0.04])[1])
    assert HOLM.format(n=3) in verdicts["H1"]["reason"]
    assert verdicts["H2"]["gate"] == verdicts["H3"]["gate"] == "open"
    # Both raw p values are below 0.05, but neither adjusted p is: neither is supported.
    assert verdicts["H2"]["verdict"] == verdicts["H3"]["verdict"] == "inconclusive"


def test_a_secondary_that_survives_holm_is_supported():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.001)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.02)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    # Holm over p 0.001, 0.001 and 0.02: both small ones become 3 * 0.001; the larger stays 0.02.
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.003)
    assert verdicts["H2"]["verdict"] == "supported"
    assert verdicts["H3"]["p_adjusted"] == pytest.approx(0.02)
    assert verdicts["H3"]["verdict"] == "supported"


def test_a_secondary_with_a_tiny_p_is_judged_below_alpha_when_the_primary_is_not_supported():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.0001)
    verdicts = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, h2, None)))
    assert verdicts["H1"]["verdict"] == "inconclusive" and verdicts["H1"]["gate"] == "primary"
    assert verdicts["H2"]["gate"] == "open" and verdicts["H3"]["gate"] == "open"
    assert verdicts["H2"]["verdict"] == "supported"
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.0003)
    assert "closed" not in verdicts["H2"]["reason"] and "gate" not in verdicts["H2"]["reason"]


def test_a_primary_just_under_alpha_is_not_below_alpha_after_holm_in_a_family_of_three():
    edge = s.estimate(0.8, 0.6, 1.0, 0.04)  # under 0.05 on its own: the primary row would hold
    others = s.estimate(0.1, 0.06, 0.14, 0.3)
    verdicts = by_id(judge(s.plan(), results_with(edge, others, others)))
    assert verdicts["H1"]["p"] == 0.04
    assert verdicts["H1"]["p_adjusted"] == pytest.approx(0.12)
    assert verdicts["H1"]["verdict"] != "supported"


def test_the_verdicts_do_not_change_when_the_order_of_the_family_is_permuted():
    results = results_with(
        s.estimate(0.8, 0.6, 1.0, 0.03),
        s.estimate(0.1, 0.06, 0.14, 0.02),
        s.estimate(0.9, 0.6, 1.2, 0.04),
    )
    base = by_id(judge(s.plan(), results))
    for order in (["H1", "H3", "H2"], ["H2", "H1", "H3"], ["H3", "H2", "H1"]):
        raw = s.plan_json()
        raw["family_structure"]["order"] = order
        permuted = judge(AnalysisPlan.model_validate(raw), results)
        assert [v["hypothesis_id"] for v in permuted] == order
        for verdict in permuted:
            same = base[verdict["hypothesis_id"]]
            for key in ("verdict", "p", "p_adjusted", "next_step", "statement", "gate"):
                assert verdict[key] == same[key]


def test_a_missing_p_counts_as_one_in_the_family_and_keeps_its_place():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.02)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, None)))
    # Holm over p 0.001, 0.02 and 1.0 (the missing one): 3 * 0.001, then 2 * 0.02, then 1.0
    assert verdicts["H1"]["p_adjusted"] == pytest.approx(0.003)
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.04)
    assert verdicts["H3"]["verdict"] == "not_computed" and verdicts["H3"]["p_adjusted"] is None


@pytest.mark.parametrize(
    ("est", "verdict", "next_step"),
    [
        (s.SUPPORTED, "supported", "write_paper"),
        (s.TRIVIAL, "trivial", "write_paper"),
        (s.CONTRADICTED, "contradicted", "write_paper"),
        (s.EQUIVALENT, "equivalent", "write_paper"),
        (s.INCONCLUSIVE, "inconclusive", "collect_more_data"),
        (None, "not_computed", "revise_plan"),
    ],
)
def test_every_verdict_of_the_h1_table_is_reachable(est, verdict, next_step):
    [h1, *_] = judge(s.plan(), results_with(est))
    assert (h1["verdict"], h1["next_step"]) == (verdict, next_step)
    assert s.plan().hypotheses[0]["interpretation"][h1["row"]]["verdict"] == verdict


def _plan_with_the_size_ruled_out_row() -> AnalysisPlan:
    raw = s.plan_json()
    table = raw["hypotheses"][0]["interpretation"]
    at = next(i for i, row in enumerate(table) if row["verdict"] == "inconclusive")
    table.insert(
        at,
        {
            "verdict": "size_ruled_out",
            "condition": {"predicted_size_ruled_out": True},
            "statement": "The statement.",
            "next_step": "write_paper",
        },
    )
    return AnalysisPlan.model_validate(raw)


@pytest.mark.parametrize(
    ("se", "verdict"),
    [
        # estimate -0.3, margin 0.5: the one-sided p that the effect is 0.5 or more is
        # norm.sf(0.8 / 0.2) = 3.2e-5, and Holm over the four groups of the family keeps it below
        (0.2, "size_ruled_out"),
        # with 0.4 the p is norm.sf(2.0) = 0.023, below 0.05 on its own and 0.091 after Holm over
        # the four groups: the 90% interval ends below the margin, and the family does not allow it
        (0.4, "inconclusive"),
    ],
)
def test_a_size_ruled_out_by_the_one_sided_test_is_judged_after_the_family_adjustment(se, verdict):
    z = NormalDist()
    est = {
        **s.estimate(
            -0.3,
            -0.3 - z.inv_cdf(0.975) * se,
            -0.3 + z.inv_cdf(0.975) * se,
            2 * z.cdf(-0.3 / se),
            low90=-0.3 - z.inv_cdf(0.95) * se,
            high90=-0.3 + z.inv_cdf(0.95) * se,
        ),
        "se": se,
    }
    [h1, *_] = judge(_plan_with_the_size_ruled_out_row(), results_with(est))
    assert h1["verdict"] == verdict


def test_no_estimate_gives_not_computed_with_the_reason():
    [h1, *_] = judge(s.plan(), results_with(None))
    assert h1["verdict"] == "not_computed"
    assert h1["p"] is None and h1["p_adjusted"] is None
    assert "did not converge" in h1["reason"]


def test_a_missing_result_is_not_computed():
    [h1, *_] = judge(s.plan(), {})
    assert h1["verdict"] == "not_computed" and "no result" in h1["reason"]


def test_flags_follow_the_rules():
    main = s.result(
        "H1-main",
        "H1",
        s.SUPPORTED,
        diagnostics=[{"check": "vif_above_10", "value": 12.0, "bad": True}],
        permutation_p=0.2,
        permutation_floor=1 / 101,
        fallback="rank_family",
    )
    fork = fork_verdict(s.plan(), s.result("H1-fork-1", "H1", s.INCONCLUSIVE, kind="fork"))
    other = fork_verdict(s.plan(), s.result("H2-fork-1", "H2", s.INCONCLUSIVE, kind="fork"))
    control = s.result("H1-nc", "H1", s.estimate(0.2, 0.1, 0.3, 0.01), kind="negative_control")
    got = flags("H1", "supported", main, [fork, other], control, 0.05)
    assert got == [
        "not_robust",
        "bad_diagnostic",
        "negative_control_associated",
        "permutation_disagrees",
        "fallback_used",
    ]


def test_main_adjustment_is_the_factor_holm_applied_to_the_main_p():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert main_adjustment(verdicts["H1"]) == pytest.approx(3.0)
    assert main_adjustment(verdicts["H2"]) == pytest.approx(2.0)
    unsupported = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, h2, h3)))
    assert main_adjustment(unsupported["H2"]) == pytest.approx(holm([0.4, 0.03, 0.04])[1] / 0.03)
    without_p = by_id(judge(s.plan(), results_with(s.SUPPORTED, None, h3)))
    assert main_adjustment(without_p["H2"]) == 1.0


def test_a_fork_is_judged_at_the_adjustment_of_its_main_program():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert verdicts["H2"]["verdict"] == "inconclusive" and verdicts["H2"]["gate"] == "open"
    fork_result = s.result("H2-fork-1", "H2", h2, kind="fork")  # equal to H2-main
    unadjusted = fork_verdict(s.plan(), fork_result)
    fork = fork_verdict(
        s.plan(), fork_result, gate="open", adjustment=main_adjustment(verdicts["H2"])
    )
    assert unadjusted["verdict"] == "supported"  # the raw p 0.03 would disagree with its main
    assert fork["verdict"] == verdicts["H2"]["verdict"]
    assert fork["p_adjusted"] == pytest.approx(0.06) and fork["gate"] == "open"
    assert "not_robust" not in flags("H2", verdicts["H2"]["verdict"], None, [fork], None, 0.05)


def test_the_flag_rate_at_a_true_permutation_p_of_0_04_is_under_five_percent():
    # Seeds: numpy default_rng(173); 4000 runs of 100 draws, each draw as extreme with chance
    # 0.04, against a model p of 0.01. The plain comparison of p with alpha would fire in about
    # 37% of them (binom.cdf(4, 100, 0.04) = 0.629 stay below); the interval rule must stay
    # under 5%.
    rng = np.random.default_rng(173)
    as_extreme = rng.binomial(100, 0.04, size=4000)
    model = s.estimate(0.5, 0.2, 0.8, 0.01)
    fired = plain = 0
    for b in as_extreme:
        p = (1 + int(b)) / 101
        result = s.result("H1-main", "H1", model, permutation_p=p, permutation_floor=1 / 101)
        fired += "permutation_disagrees" in flags("H1", "supported", result, [], None, 0.05)
        plain += p >= 0.05
    assert plain / 4000 > 0.3
    assert fired / 4000 < 0.05


def equivalence_plan():
    """The plan whose H2 predicts no effect beyond its margin: its supported row reads no p."""
    raw = s.plan_json()
    h2 = next(h for h in raw["hypotheses"] if h["id"] == "H2")
    h2["decision_rule"]["direction"] = "≈ 0"
    h2["interpretation"] = [
        {
            "verdict": "supported",
            "condition": {"equivalence_interval_within_sesoi": True},
            "statement": "The effect is equivalent to none.",
            "next_step": "write_paper",
        },
        {
            "verdict": "contradicted",
            "condition": {"equivalence_interval_outside_sesoi": True},
            "statement": "The effect is beyond the margin.",
            "next_step": "write_paper",
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": "The data do not settle it.",
            "next_step": "collect_more_data",
        },
        {
            "verdict": "not_computed",
            "condition": {"estimate_available": False},
            "statement": "No estimate.",
            "next_step": "revise_plan",
        },
    ]
    return AnalysisPlan.model_validate(raw)


def test_a_no_effect_hypothesis_reads_the_interval_of_level_one_minus_two_alpha():
    # the wider interval crosses the margin of 0.05 in both cases; the narrower one decides
    within = s.estimate(0.0, -0.06, 0.06, 0.9, low90=-0.04, high90=0.04)
    beyond = s.estimate(0.08, 0.04, 0.12, 0.001, low90=0.06, high90=0.10)
    for estimate, verdict in ((within, "supported"), (beyond, "contradicted")):
        h2 = by_id(judge(equivalence_plan(), results_with(s.SUPPORTED, estimate)))["H2"]
        assert h2["verdict"] == verdict
    crossing = s.estimate(0.08, 0.02, 0.14, 0.001, low90=0.04, high90=0.12)
    h2 = by_id(judge(equivalence_plan(), results_with(s.SUPPORTED, crossing)))["H2"]
    assert h2["verdict"] == "inconclusive"


def _plan_with_rule(**rule):
    raw = s.plan_json()
    h1 = next(h for h in raw["hypotheses"] if h["id"] == "H1")
    h1["decision_rule"].update(rule)
    return AnalysisPlan.model_validate(raw)


def _h1_verdict(plan, est):
    return by_id(judge(plan, results_with(est)))["H1"]


@pytest.mark.parametrize(
    ("rule", "est"),
    [
        # a logistic main program that fell back to chi-square: V cannot be negative, so the sign
        # of the plan must not read "the sign is positive" against `< 0`
        (
            {"metric": "log_odds_ratio", "direction": "< 0", "sesoi": 0.5},
            s.estimate(0.6, 0.5, 0.7, 0.001, metric="cramers_v"),
        ),
        # the same with `> 0`: V 0.6 must not read supported, V 0.2 must not read trivial
        (
            {"metric": "log_odds_ratio", "direction": "> 0", "sesoi": 0.5},
            s.estimate(0.6, 0.5, 0.7, 0.001, metric="cramers_v"),
        ),
        (
            {"metric": "log_odds_ratio", "direction": "> 0", "sesoi": 0.5},
            s.estimate(0.2, 0.15, 0.25, 0.001, metric="cramers_v"),
        ),
        # a likelihood ratio has no interval: its interval is the statistic itself
        (
            {"metric": "likelihood_ratio", "direction": "≈ 0", "sesoi": 3.0},
            s.estimate(2.0, 2.0, 2.0, 0.4, metric="likelihood_ratio"),
        ),
        # a predicted sign on a metric that is never negative, with the metric as planned
        (
            {"metric": "cramers_v", "direction": "< 0", "sesoi": 0.1},
            s.estimate(0.3, 0.2, 0.4, 0.001, metric="cramers_v"),
        ),
    ],
)
def test_a_result_the_margin_or_sign_cannot_be_read_on_is_inconclusive_with_the_reason(rule, est):
    verdict = _h1_verdict(_plan_with_rule(**rule), est)
    assert verdict["verdict"] == "inconclusive"
    assert verdict["row"] is None and verdict["next_step"] is None
    assert verdict["statement"] == verdict["reason"]
    assert any(w in verdict["reason"] for w in ("cannot be held", "cannot be read", "no interval"))


def _diagnosed_plan(power=0.935, alpha=0.0125):
    body = s.plan_json()
    body["design_diagnosis"] = {"hypotheses": {"H1": {"alpha": alpha, "power": {"value": power}}}}
    return AnalysisPlan.model_validate(body)


def test_realised_power_sits_next_to_the_planned_power_and_is_the_housing_value():
    plan = _diagnosed_plan()
    wide = {**s.SUPPORTED, "se": 0.2259}  # margin 0.5, alpha 0.0125: about 0.388
    results = results_with(wide)
    found = realised_power(plan, results, judge(plan, results))
    assert found["H1"]["planned"] == 0.935
    assert found["H1"]["realised"] == pytest.approx(0.388, abs=0.002)
    assert set(found) == {"H1"}  # H2 and H3 have no diagnosis in this plan


def test_a_plan_without_a_diagnosis_still_gets_its_realised_power_at_the_plan_alpha():
    results = results_with({**s.SUPPORTED, "se": 0.2259})
    body = s.plan_json()
    body["design_diagnosis"] = {}
    bare = AnalysisPlan.model_validate(body)
    found = realised_power(bare, results, judge(bare, results))["H1"]
    assert found["planned"] is None
    alpha = bare.hypotheses[0]["decision_rule"]["alpha"]
    normal = NormalDist()
    shift, critical = 0.5 / 0.2259, normal.inv_cdf(1 - alpha / 2)
    # a two-sided z test counts both tails
    assert found["realised"] == pytest.approx(
        normal.cdf(shift - critical) + normal.cdf(-shift - critical)
    )
