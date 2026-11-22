import pytest
from logos_contract.handoff_finding import FindingAnswer
from scipy import stats

from logos_analysis.finding import bound_of, claim_kind_of
from logos_analysis.verdict import row_index, rules_out, sign_fact, verdict_at_alpha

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


@pytest.mark.parametrize(
    ("rivals", "open_columns", "kind"),
    [
        ([], [], "effect"),  # the positive control: nothing stays open
        ([{"kind": "confounder", "columns": [], "handled": True}], [], "effect"),
        # a cause that no column measures stays a rival: adjustment does not make an effect
        ([{"kind": "confounder", "columns": [], "statement": "unmeasured"}], [], "associates"),
        ([{"kind": "confounder", "columns": ["grade"], "statement": "grade"}], [], "associates"),
        ([], ["grade"], "associates"),
    ],
)
def test_an_adjusted_answer_is_called_an_effect_only_when_no_rival_stays_open(
    rivals, open_columns, kind
):
    hypothesis = {"id": "H1", "claim_type": "causal", "rivals": rivals}
    assert claim_kind_of([], hypothesis, [], open_columns, False)[0] == kind


@pytest.mark.parametrize(
    ("direction", "estimate_", "se", "sesoi", "predicted", "verdict"),
    [
        (">0", -0.765, 0.4403, 1.0, "above", "inconclusive"),  # paid tutoring and the grade
        ("<0", 0.765, 0.4403, 1.0, "below", "inconclusive"),
        (">0", -0.765, 1.2, 1.0, "above", "inconclusive"),  # a wider interval: nothing ruled out
        ("!=0", 0.02, 0.05, 0.5, None, "inconclusive"),  # either sign: both sides are ruled out
        (">0", -1.2523, 0.5418, 1.0, "above", "contradicted"),  # a CI wholly on the opposite side
        (">0", -1.2523, 2.0, 1.0, "above", "contradicted"),  # control: a CI that crosses +margin
    ],
)
def test_the_sides_ruled_out_are_the_one_sided_tests_against_the_margin_at_five_percent(
    direction, estimate_, se, sesoi, predicted, verdict
):
    z = stats.norm.ppf(0.95)
    found = rules_out(direction, sesoi, (estimate_ - z * se, estimate_ + z * se))
    # the closed form: the effect is shown short of the margin on a side when the one-sided test
    # of a null at or beyond it rejects at 0.05
    short = {
        "above": stats.norm.sf((sesoi - estimate_) / se) < 0.05,
        "below": stats.norm.sf((estimate_ + sesoi) / se) < 0.05,
    }
    assert found.predicted == predicted
    assert set(found.sides) == {side for side, hit in short.items() if hit}
    assert found.predicted_size == (predicted is not None and short[predicted])
    answer = FindingAnswer(
        premise="the plan as locked",
        verdict=verdict,
        claim="inconclusive",
        ci90_low=estimate_ - z * se,
        ci90_high=estimate_ + z * se,
    )
    rule = {"decision_rule": {"direction": direction, "sesoi": sesoi}}
    bound = bound_of(rule, answer)
    assert (bound.ruled_out, bound.predicted, bound.margin) == (list(found.sides), predicted, sesoi)
    # fewer than two agreeing computations: the bound says so, in data (S5)
    assert bound_of(rule, answer, "computed once").computations == "computed once"
    assert bound_of(rule, answer, "agreed").computations is None


def test_an_interval_that_is_missing_or_a_direction_that_says_nothing_rules_out_nothing():
    assert rules_out(">0", 1.0, (None, 0.5)) is None
    assert rules_out("unknown", 1.0, (-0.5, 0.5)) is None
    assert rules_out(">0", None, (-0.5, 0.5)).sides == ()  # without a margin, no size to rule out
