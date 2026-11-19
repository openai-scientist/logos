import pytest
from logos_analysis.verdict import facts, row_index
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
