"""The rule applied by its tests: the same conclusion as the interval read alone, the adjustment
within a design and across a family, and no dependence on the order the results came in."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from logos_design import rules

from logos_execution.decide import Claimed, adjust, answer_of, decide
from logos_execution.evidence import bootstrap, corrected_t, registered

MARGIN = rules.comparison(sesoi=0.02, higher_is_better=True, compared="B", reference="A")
SIGN = rules.comparison(sesoi=None, higher_is_better=True, compared="B", reference="A")
LOWER = rules.comparison(sesoi=0.5, higher_is_better=False, compared="B", reference="A")


@pytest.mark.parametrize("rule", [MARGIN, SIGN, LOWER])
@pytest.mark.parametrize("estimate", [-0.08, -0.03, -0.01, 0.0, 0.004, 0.015, 0.03, 0.05, 0.9])
@pytest.mark.parametrize("se", [0.001, 0.006, 0.02, 0.3])
def test_with_no_adjustment_the_tests_give_the_conclusion_of_the_interval(rule, estimate, se):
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


def test_the_conclusions_do_not_depend_on_the_order_the_results_came_in():
    tests = _family(0.0285, 0.05, 0.003, 0.021, -0.01)
    first = {d.key: d for d in decide(tests, within={}, family="holm", level="confirmation")}
    for seed in range(5):
        shuffled = tests[:]
        random.Random(seed).shuffle(shuffled)
        again = {d.key: d for d in decide(shuffled, within={}, family="holm", level="confirmation")}
        assert again == first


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


def _confirmed(*estimates):
    """One reading per hypothesis, each on its sealed rows with a standard error of 1."""
    from logos_execution.family import Reading

    claimed = [Claimed(key=f"{k}/sealed/E1", design=k, member=k,
                       rule=LOWER.model_copy(update={"higher_is_better": True}),
                       evidence=registered(x, x - 1.959963984540054, x + 1.959963984540054, n=1000))
               for k, x in estimates]  # fmt: skip
    return [
        Reading(design=d.key[0], member=d.key[0], part="sealed", key=d.key, item="E1",
                level="confirmation", reasons=["sealed"], decision=d)
        for d in decide(claimed, within={}, family="holm", level="confirmation")
    ]  # fmt: skip


def _beside(design, estimate, main="better_size_unclear", half=1.0):
    from logos_execution.forks import ForkReading

    rule = LOWER.model_copy(update={"higher_is_better": True})
    [d] = decide([Claimed(key="E1", design=design, member=design, rule=rule,
                          evidence=registered(estimate, estimate - half, estimate + half, n=1000))],
                 within={}, family=None, level="exploration")  # fmt: skip
    return ForkReading(design=design, member=design, part="sealed", fork=f"f{estimate}", kind="run",
                       name=f"check {estimate}", key="E1", decision=d, main=main,
                       holds=d.conclusion == main)  # fmt: skip


def test_checks_that_contradict_a_claim_are_told_and_leave_its_level():
    from logos_execution.family import with_forks

    checks = [_beside("A", x, "better_meaningful") for x in (0.0, 0.5)]
    [r] = with_forks(_confirmed(("A", 4.0)), checks)
    assert r.level == "confirmation" and len(r.fragile) == 2
