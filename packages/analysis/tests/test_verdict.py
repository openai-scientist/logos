import pytest

from logos_analysis.equivalence import outside_p
from logos_analysis.verdict import facts, outside_p_value, row_index, sign_fact, verdict_at_alpha

TABLE = [
    {"verdict": "supported", "condition": {"p_below_adjusted_alpha": True, "sign": "predicted"}},
    {"verdict": "contradicted", "condition": {"never": True}},
    {"verdict": "inconclusive", "condition": {"otherwise": True}},
    {"verdict": "not_computed", "condition": {"estimate_available": False}},
]
RULE = {"direction": "> 0", "sesoi": 0.1, "alpha": 0.05}


def estimate(value: float, p: float) -> dict:
    return {
        "value": value,
        "ci_low": value - 0.2,
        "ci_high": value + 0.2,
        "ci90_low": value - 0.15,
        "ci90_high": value + 0.15,
        "p_value": p,
    }


def test_the_sign_is_read_against_the_direction():
    assert sign_fact(0.3, ">0") == "predicted"
    assert sign_fact(0.3, "<0") == "opposite"
    assert sign_fact(0.3, "!=0") == "predicted"
    assert sign_fact(0.0, ">0") == "none"


def test_the_first_row_that_holds_wins_and_never_and_unavailable_rows_are_skipped():
    assert row_index(TABLE, {"p_below_adjusted_alpha": True, "sign": "predicted"}) == 0
    assert row_index(TABLE, {"p_below_adjusted_alpha": False, "sign": "predicted"}) == 2
    assert row_index([TABLE[0]], {"p_below_adjusted_alpha": False}) is None


def test_the_verdict_uses_the_level_of_the_rule_and_reads_inconclusive_when_no_row_holds():
    assert verdict_at_alpha(estimate(0.3, 0.01), TABLE, RULE) == "supported"
    assert verdict_at_alpha(estimate(0.3, 0.2), TABLE, RULE) == "inconclusive"
    assert verdict_at_alpha(estimate(0.3, 0.2), [TABLE[0]], RULE) == "inconclusive"


def test_the_outside_fact_reads_the_test_when_given_and_the_90_percent_interval_otherwise():
    # The 90% interval [0.15, 0.45] lies above the margin of 0.1.
    key = "equivalence_interval_outside_sesoi"
    beyond = estimate(0.3, 0.01)
    assert facts(beyond, RULE, True)[key] is True
    # A family adjustment that leaves the test above alpha takes the claim back.
    assert facts(beyond, RULE, True, outside_below=False)[key] is False
    assert facts(estimate(0.1, 0.5), RULE, False)[key] is False
    assert facts(beyond, {**RULE, "sesoi": None}, True, outside_below=True)[key] is False


def test_a_family_of_one_reads_the_outside_test_from_the_standard_error():
    table = [
        {"verdict": "contradicted", "condition": {"equivalence_interval_outside_sesoi": True}},
        {"verdict": "inconclusive", "condition": {"otherwise": True}},
    ]
    # The listed 90% interval (+/- 0.15) touches the band, the standard error says it is beyond.
    near = {**estimate(0.2, 0.001), "se": 0.03}
    assert verdict_at_alpha(near, table, RULE) == "contradicted"
    assert outside_p_value(near, RULE) == pytest.approx(outside_p(0.2, 0.03, 0.1))
    assert verdict_at_alpha(estimate(0.2, 0.001), table, RULE) == "inconclusive"  # no se: interval
    assert outside_p_value(estimate(0.2, 0.001), RULE) is None
