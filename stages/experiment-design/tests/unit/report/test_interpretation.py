import math

import pytest
from logos_analysis.verdict import facts, row_index, verdict_at_alpha
from logos_engine.harness.contract import no_unreferenced_digits

from logos_experiment_design.report.interpretation import (
    interpretation,
)

RULE = {
    "alpha": 0.05,
    "sesoi": 0.5,
    "sesoi_source": "x",
    "direction": "> 0",
    "metric": "difference",
}


def test_statements_carry_no_digit_outside_a_placeholder() -> None:
    for direction in ("> 0", "< 0", "!= 0"):
        for label in ("confirmatory", "exploratory"):
            rows = interpretation("H12", {**RULE, "direction": direction}, label)
            for row in rows:
                assert no_unreferenced_digits(row["statement"], allowed=lambda _: False).ok
    joined = " ".join(row["statement"] for row in interpretation("H1", RULE, "confirmatory"))
    for field in ("estimate", "interval", "sesoi", "p_value"):
        assert "{{ref:H1." + field + "}}" in joined


@pytest.mark.parametrize(
    ("direction", "value", "verdict"),
    [
        # A significant estimate inside the margin with the predicted sign is small: trivial.
        ("> 0", 0.646, "trivial"),
        ("< 0", -0.646, "trivial"),
        # The same estimate with the opposite sign meets the hypothesis's falsification: it is
        # contradicted, however small.
        ("< 0", 0.646, "contradicted"),
        ("> 0", -0.646, "contradicted"),
    ],
)
def test_a_significant_estimate_of_the_opposite_sign_is_contradicted_even_inside_the_margin(
    direction, value, verdict
) -> None:
    rule = {**RULE, "direction": direction, "sesoi": 1.0}
    rows = interpretation("H1", rule, "confirmatory")
    estimate = {
        "value": value,
        "ci_low": value - 0.073,
        "ci_high": value + 0.073,
        "ci90_low": value - 0.061,
        "ci90_high": value + 0.061,
    }
    held = facts(estimate, rule, p_below=True, tost_below=True)
    assert rows[row_index(rows, held)]["verdict"] == verdict


def _run1_estimate(se: float) -> dict:
    # Paid tutoring and the grade: estimate -0.765 on a normal interval (a difference of points).
    value = -0.765
    return {
        "value": value,
        "se": se,
        "p_value": math.erfc(abs(value) / se / 2**0.5),
        "ci_low": value - 1.959964 * se,
        "ci_high": value + 1.959964 * se,
        "ci90_low": value - 1.644854 * se,
        "ci90_high": value + 1.644854 * se,
    }


@pytest.mark.parametrize(
    ("direction", "mirrored", "se", "sesoi", "verdict"),
    [
        # The predicted gain of one point or more is ruled out: the 90% interval ends below it.
        ("> 0", False, 0.4403, 1.0, "size_ruled_out"),
        ("< 0", True, 0.4403, 1.0, "size_ruled_out"),
        # Positive control: with a standard error of 1.2 the 90% interval reaches past one.
        ("> 0", False, 1.2, 1.0, "inconclusive"),
        ("< 0", True, 1.2, 1.0, "inconclusive"),
        # A hypothesis of either sign has no predicted size to rule out.
        ("!= 0", False, 0.4403, 1.0, "inconclusive"),
    ],
)
def test_a_predicted_size_the_interval_rules_out_is_its_own_verdict(
    direction, mirrored, se, sesoi, verdict
) -> None:
    rule = {**RULE, "direction": direction, "sesoi": sesoi}
    estimate = _run1_estimate(se)
    if mirrored:
        # the mirror of the estimate: the same data against a prediction of a negative effect
        estimate = {
            **estimate,
            "value": -estimate["value"],
            "ci_low": -estimate["ci_high"],
            "ci_high": -estimate["ci_low"],
            "ci90_low": -estimate["ci90_high"],
            "ci90_high": -estimate["ci90_low"],
        }
    rows = interpretation("H1", rule, "confirmatory")
    assert verdict_at_alpha(estimate, rows, rule) == verdict
