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
