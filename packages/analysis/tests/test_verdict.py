import pytest

from logos_analysis.finding import claim_kind_of
from logos_analysis.verdict import row_index, sign_fact, verdict_at_alpha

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
