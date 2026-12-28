"""The rule applied by its tests: the same conclusion as the interval read alone, the adjustment
within a design and across a family, and no dependence on the order the results came in."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from logos_design import rules
from logos_design.model import Rule

from logos_execution.decide import Claimed, adjust, answer_of, behind, decide
from logos_execution.evidence import bootstrap, corrected_t, registered, spread

MARGIN = rules.comparison(sesoi=0.02, higher_is_better=True, compared="B", reference="A")
SIGN = rules.comparison(sesoi=None, higher_is_better=True, compared="B", reference="A")
LOWER = rules.comparison(sesoi=0.5, higher_is_better=False, compared="B", reference="A")


@pytest.mark.parametrize("rule", [MARGIN, SIGN, LOWER])
@pytest.mark.parametrize("estimate", [-0.08, -0.01, 0.0, 0.015, 0.05])
def test_with_no_adjustment_the_tests_give_the_conclusion_of_the_interval(rule, estimate):
    se = 0.006
    evidence = registered(estimate, estimate - 1.959963984540054 * se,
                          estimate + 1.959963984540054 * se, n=100)  # fmt: skip
    low, high = evidence.interval()
    [decision] = decide(
        [Claimed(key="k", design="d", member="H1", rule=rule, evidence=evidence)],
        within={}, family=None, level="confirmation",
    )  # fmt: skip
    assert decision.conclusion == rules.apply(rule, low, high)


def test_the_corrected_t_widens_the_naive_interval_by_the_overlap_of_training_sets():
    diffs = [0.01, 0.03, 0.02, 0.04, 0.0, 0.02, 0.03, 0.01, 0.02, 0.02]
    naive = corrected_t(diffs, 0.0)
    corrected = corrected_t(diffs, 1 / 4)  # five folds: n_test / n_train = 1/4
    assert corrected.se == pytest.approx(naive.se * (1 + 10 / 4) ** 0.5)
    assert corrected.df == 9
    assert corrected.interval()[0] < naive.interval()[0]


def test_the_bootstrap_p_value_counts_the_draws_on_the_other_side():
    draws = [i / 1000 for i in range(-49, 951)]  # 49 of 1000 at or below zero
    ev = bootstrap(0.45, draws, n=500)
    assert ev.p_above(0.0) == pytest.approx((50 + 1) / 1001)
    assert ev.interval()[0] == pytest.approx(-0.024)


def test_holm_and_benjamini_hochberg_follow_their_definitions():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}
    assert adjust(p, "holm") == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert adjust(p, "benjamini_hochberg") == pytest.approx(
        {"d": 0.02, "a": 0.02, "c": 0.04, "b": 0.04}
    )
    assert adjust(p, "bonferroni") == pytest.approx({"d": 0.02, "a": 0.04, "c": 0.12, "b": 0.16})
    assert adjust({"a": 0.2}, "holm") == {"a": 0.2}


def _family(*estimates: float, se: float = 0.004) -> list[Claimed]:
    return [
        Claimed(
            key=f"H{i}",
            design=f"D{i}",
            member=f"H{i}",
            rule=MARGIN,
            evidence=registered(e, e - 1.96 * se, e + 1.96 * se, n=100),
        )  # fmt: skip
        for i, e in enumerate(estimates, start=1)
    ]


def test_a_family_read_by_holm_holds_each_claim_to_its_share_of_the_level():
    # each passes the margin alone (p ~ 0.034); three of them together do not, by Holm
    tests = _family(0.0285, 0.0285, 0.0285)
    alone = decide(tests[:1], within={}, family="holm", level="confirmation")[0]
    assert alone.conclusion == "better_meaningful" and alone.adjusted_by == "none"
    together = {d.key: d for d in decide(tests, within={}, family="holm", level="confirmation")}
    assert {d.conclusion for d in together.values()} == {"better_size_unclear"}
    assert together["H1"].p_adjusted["beyond_margin"] > together["H1"].p["beyond_margin"]
    assert together["H1"].read_with == ["H2", "H3"]
    # a strong result stays: Holm's first step is the only one that needs its full share
    mixed = {d.key: d for d in decide(_family(0.0285, 0.05, 0.06), within={}, family="holm",
                                      level="confirmation")}  # fmt: skip
    assert mixed["H2"].conclusion == mixed["H3"].conclusion == "better_meaningful"


def test_at_exploration_or_separately_no_level_is_shared_across_the_family():
    tests = _family(0.0285, 0.0285, 0.0285)
    for family, level in (("holm", "exploration"), ("separate", "confirmation"),
                          ("all", "confirmation")):  # fmt: skip
        found = {d.key: d for d in decide(tests, within={}, family=family, level=level)}
        assert found["H1"].conclusion == "better_meaningful"
        assert found["H1"].adjusted_by == "none"


def test_the_conclusions_do_not_depend_on_the_order_the_results_came_in():
    tests = _family(0.0285, 0.05, 0.003, 0.021, -0.01)
    first = {d.key: d for d in decide(tests, within={}, family="holm", level="confirmation")}
    for seed in range(5):
        shuffled = tests[:]
        random.Random(seed).shuffle(shuffled)
        again = {d.key: d for d in decide(shuffled, within={}, family="holm", level="confirmation")}
        assert again == first


def test_a_description_reads_its_precision_and_a_clustering_its_stability():
    rule = rules.precision_rule(0.05)
    found = decide(
        [
            Claimed(key="d", design="D2", member="Q1", rule=rule,
                 evidence=registered(0.4, 0.37, 0.43, n=900)),
            Claimed(key="s", design="D3", member="Q2", rule=rules.stability_rule(0.75),
                 evidence=spread([0.8, 0.9, 0.7])),
        ],
        within={}, family=None, level="exploration",
    )  # fmt: skip
    assert found[0].conclusion == "precise_enough"
    assert found[1].conclusion == "stable"


def test_only_comparison_rules_have_tests():
    with pytest.raises(ValueError):
        behind(Rule(template="precision", target=0.1, text="t"), spread([1.0]))


def test_the_interval_shown_is_at_the_level_the_plan_tests_at():
    evidence = registered(0.03, 0.03 - 1.959963984540054 * 0.01,
                          0.03 + 1.959963984540054 * 0.01, n=100)  # fmt: skip
    claimed = [Claimed(key="k", design="d", member="H1", rule=SIGN, evidence=evidence)]
    [usual] = decide(claimed, within={}, family=None, level="confirmation")
    [strict] = decide(claimed, within={}, family=None, level="confirmation", alpha=0.01)
    assert usual.interval == pytest.approx(evidence.interval(0.95))
    assert strict.interval == pytest.approx(evidence.interval(0.99))
    assert strict.interval[0] < usual.interval[0]


@pytest.mark.parametrize("direction", ["decrease", "no_difference"])
def test_a_claim_beyond_the_size_on_the_worse_side_is_adjusted_like_one_on_the_better(direction):
    """Six effects of exactly the size that matters, on the worse side: each alone crosses it by
    chance once in 40, and the first that does is no finding of six."""
    plan = SimpleNamespace(
        question=SimpleNamespace(
            hypothesis={"direction": direction}, question_type="compare_groups"
        ),
        analysis=SimpleNamespace(rule=MARGIN),
    )
    tests = _family(-0.0285, *[-0.02] * 5)
    alone = decide(tests[:1], within={}, family="holm", level="confirmation")[0]
    beyond = "yes" if direction == "decrease" else "no"
    assert answer_of(alone, plan) == beyond
    together = decide(tests, within={}, family="holm", level="confirmation")
    assert answer_of(together[0], plan) != beyond
    sure = decide(_family(-0.05, *[-0.02] * 5), within={}, family="holm", level="confirmation")
    assert answer_of(sure[0], plan) == beyond
