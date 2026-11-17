"""The stakes of a hypothesis: the smallest detectable effect, the scenario table, the sign and size
errors and the fixed table of what each verdict would change, all computed by code."""

import math

import pytest
from scipy.stats import norm

from logos_hypothesis.evidence import stakes
from logos_hypothesis.evidence.models import GapType, MapCell

# The table of what a verdict changes, cell by cell: the state of the claim's cell, the verdict,
# the label and whether it changes what is known.
TABLE = [
    (stakes.NO_CARD, "supported", "first_estimate", True),
    (stakes.NO_CARD, "contradicted", "first_estimate_unexpected_direction", True),
    (stakes.NO_CARD, "equivalent", "first_shown_negligible", True),
    (stakes.NO_CARD, "inconclusive", "no_change", False),
    (stakes.CONFLICTING, "supported", "tips_toward_one_side", True),
    (stakes.CONFLICTING, "contradicted", "tips_toward_the_other_side", True),
    (stakes.CONFLICTING, "equivalent", "narrows_toward_zero", True),
    (stakes.CONFLICTING, "inconclusive", "no_change", False),
    (stakes.AGREE_FEW, "supported", "reinforces_and_narrows_if_tighter", True),
    (stakes.AGREE_FEW, "contradicted", "challenges_the_agreement", True),
    (stakes.AGREE_FEW, "equivalent", "challenges_the_agreement", True),
    (stakes.AGREE_FEW, "inconclusive", "no_change", False),
    (stakes.AGREE_PRECISE, "supported", "no_change_unless_the_interval_is_narrower", False),
    (stakes.AGREE_PRECISE, "contradicted", "strong_challenge", True),
    (stakes.AGREE_PRECISE, "equivalent", "strong_challenge", True),
    (stakes.AGREE_PRECISE, "inconclusive", "no_change", False),
]


@pytest.mark.parametrize(("state", "verdict", "label", "changes"), TABLE)
def test_each_cell_of_the_knowledge_table(state, verdict, label, changes):
    assert stakes.knowledge_change(state, verdict) == (label, changes)


def test_the_table_has_exactly_the_four_states_and_the_four_verdicts():
    assert {(s, v) for s, v, _, _ in TABLE} == {
        (s, v) for s, row in stakes.KNOWLEDGE_CHANGE.items() for v in row
    }
    assert len(TABLE) == 16


def test_a_significant_effect_inside_the_margin_reads_as_negligible():
    assert stakes.knowledge_change(stakes.NO_CARD, "trivial") == ("first_shown_negligible", True)


def _cell(**fields):
    return MapCell(exposure="e", outcome="o", **fields)


def test_the_state_of_a_cell_comes_from_its_studies_conflict_and_certainty():
    assert stakes.cell_state(None) == stakes.NO_CARD
    assert stakes.cell_state(_cell(study_count=0)) == stakes.NO_CARD
    assert stakes.cell_state(_cell(study_count=4, gaps=[GapType.conflicting])) == (
        stakes.CONFLICTING
    )
    assert stakes.cell_state(_cell(study_count=2, certainty="high")) == stakes.AGREE_FEW
    assert stakes.cell_state(_cell(study_count=3, certainty="low")) == stakes.AGREE_FEW
    assert stakes.cell_state(_cell(study_count=3, certainty="moderate")) == stakes.AGREE_PRECISE


def _gelman_carlin(r, n, alpha):
    """Power, wrong-sign share and exaggeration in closed form (Gelman and Carlin 2014): the
    estimate over its error is normal around lam, and significant beyond z."""
    lam = math.atanh(r) * math.sqrt(n - 3)
    z = norm.isf(alpha / 2)
    upper, lower = norm.sf(z - lam), norm.cdf(-z - lam)
    power = upper + lower
    size = lam * upper + norm.pdf(z - lam) + norm.pdf(z + lam) - lam * lower
    return power, lower / power, size / power / lam


def test_the_worked_example_eight_hundred_rows_and_three_hypotheses():
    alpha = 0.05 / 3
    power_10, _, _ = stakes.sign_and_size_errors(0.10, 800, alpha)
    power_05, wrong_05, ratio_05 = stakes.sign_and_size_errors(0.05, 800, alpha)
    assert power_10 == pytest.approx(0.67, abs=0.02)
    assert power_05 == pytest.approx(0.16, abs=0.02)
    assert ratio_05 >= 1.7
    for found, expected in zip(
        (power_05, wrong_05, ratio_05), _gelman_carlin(0.05, 800, alpha), strict=True
    ):
        assert found == pytest.approx(expected, rel=1e-3, abs=1e-6)


def test_the_chance_of_supported_is_the_power_of_the_one_side_when_no_equivalence_can_hold():
    # a margin far below the error: the equivalence test never passes, so trivial and equivalent
    # never happen and supported is significant with the predicted sign
    n, alpha, r = 400, 0.05, 0.12
    chances = stakes.verdict_chances(r, n, alpha, "> 0", 1e-4)
    lam = math.atanh(r) * math.sqrt(n - 3)
    assert chances["supported"] == pytest.approx(norm.sf(norm.isf(alpha / 2) - lam), abs=1e-3)
    assert chances["contradicted"] == pytest.approx(norm.cdf(-norm.isf(alpha / 2) - lam), abs=1e-4)
    assert chances["trivial"] == chances["equivalent"] == 0
    assert sum(chances.values()) == pytest.approx(1)


def test_at_zero_with_many_rows_the_negligible_verdict_dominates():
    chances = stakes.verdict_chances(0.0, 5000, 0.05, "> 0", 0.1)
    assert chances["equivalent"] > 0.9
    # a claim of either sign is never contradicted
    assert stakes.verdict_chances(0.3, 200, 0.05, "!= 0", 0.1)["contradicted"] == 0


def _hypothesis(**fields):
    return {
        "origin": "literature",
        "prediction": "> 0",
        "sesoi_suggestion": {"value": 0.1, "metric": "correlation"},
        "prior_effect_range": {"measure": "correlation", "low": 0.05, "high": 0.25},
        **fields,
    }


def test_the_stakes_of_a_literature_hypothesis_hold_every_scenario():
    found = stakes.stakes(_hypothesis(), None, 800, 3)
    assert found.mde == pytest.approx(0.114, abs=0.001)
    assert found.confirmation_rows == 800
    assert [s.name for s in found.scenarios] == [
        "zero",
        "plus the smallest effect of interest",
        "minus the smallest effect of interest",
        "low end of the published range",
        "high end of the published range",
        "low end of the published range, reversed",
    ]
    high = found.scenarios[4]
    assert high.changes_understanding and "first estimate" in high.note
    assert 0 <= found.p_no_change <= 1
    assert "power is 16%" in found.sign_error_note
    assert "times the truth" in found.magnitude_error_note


def test_a_precise_agreeing_cell_changes_less_than_an_empty_one():
    precise = _cell(study_count=5, certainty="high")
    assert (
        stakes.stakes(_hypothesis(), precise, 800, 3).p_no_change
        > stakes.stakes(_hypothesis(), None, 800, 3).p_no_change
    )


def test_a_larger_family_lowers_the_level_and_raises_the_mde():
    one = stakes.stakes(_hypothesis(), None, 800, 1).mde
    five = stakes.stakes(_hypothesis(), None, 800, 5).mde
    assert five > one


def test_a_data_hypothesis_has_only_the_mde():
    found = stakes.stakes(_hypothesis(origin="data", prior_effect_range=None), None, 800, 3)
    assert found.mde == pytest.approx(0.114, abs=0.001)
    assert found.scenarios == [] and found.p_no_change is None
    assert "exploration rows" in found.sign_error_note


def test_an_empty_cell_the_search_did_not_read_states_no_change_of_knowledge():
    # Records returned for the cell were never screened, so the empty cell shows no absence of
    # prior studies; "a result changes nothing known with a chance of 0%" would rest on nothing.
    unread = _cell(study_count=0, gaps=[GapType.no_studies], sources_answered=2, unscreened=359)
    found = stakes.stakes(_hypothesis(), unread, 800, 3)
    assert found.mde == pytest.approx(0.114, abs=0.001)
    assert found.scenarios == [] and found.p_no_change is None
    assert "359 records for it that were never screened" in found.sign_error_note
    assert "changes nothing known" not in stakes.line(found)
    # positive control: a cell the search read in full keeps the scenarios and the chance
    read = _cell(study_count=0, gaps=[GapType.no_studies], sources_answered=2, unscreened=0)
    kept = stakes.stakes(_hypothesis(), read, 800, 3)
    assert len(kept.scenarios) == 6 and kept.p_no_change is not None
    assert "changes nothing known" in stakes.line(kept)


def test_without_a_published_row_count_nothing_is_computed():
    found = stakes.stakes(_hypothesis(), None, None, 3)
    assert found.mde is None and found.scenarios == []


def test_the_confirmation_rows_come_from_the_published_split():
    assert stakes.confirmation_rows({"split": {"parts": {"confirmation": 640}}}) == 640
    # the rows complete on the columns of the split are the ones that carry power
    both = {"parts": {"confirmation": 26928}, "sizes": {"confirmation": 12324}}
    assert stakes.confirmation_rows({"split": both}) == 12324
    assert stakes.confirmation_rows({"split": {"parts": {}}}) is None
    assert stakes.confirmation_rows(None) is None


def test_a_standardized_mean_difference_reads_as_a_correlation_and_a_ratio_does_not():
    assert stakes.as_correlation(0.2, "standardized mean difference") == pytest.approx(
        0.2 / math.sqrt(4.04)
    )
    assert stakes.as_correlation(1.5, "odds ratio") is None


# The same table for a hypothesis of no effect: its supported verdict says the effect is negligible
# and its contradicted verdict says an effect lies beyond the margin, as the studies report one.
NO_EFFECT_TABLE = [
    (stakes.NO_CARD, "supported", "first_shown_negligible", True),
    (stakes.NO_CARD, "contradicted", "first_estimate", True),
    (stakes.NO_CARD, "inconclusive", "no_change", False),
    (stakes.CONFLICTING, "supported", "narrows_toward_zero", True),
    (stakes.CONFLICTING, "contradicted", "tips_toward_one_side", True),
    (stakes.CONFLICTING, "inconclusive", "no_change", False),
    (stakes.AGREE_FEW, "supported", "challenges_the_agreement", True),
    (stakes.AGREE_FEW, "contradicted", "reinforces_and_narrows_if_tighter", True),
    (stakes.AGREE_FEW, "inconclusive", "no_change", False),
    (stakes.AGREE_PRECISE, "supported", "strong_challenge", True),
    (stakes.AGREE_PRECISE, "contradicted", "no_change_unless_the_interval_is_narrower", False),
    (stakes.AGREE_PRECISE, "inconclusive", "no_change", False),
]


@pytest.mark.parametrize(("state", "verdict", "label", "changes"), NO_EFFECT_TABLE)
def test_each_cell_of_the_knowledge_table_for_a_hypothesis_of_no_effect(
    state, verdict, label, changes
):
    assert stakes.knowledge_change(state, verdict, "≈ 0") == (label, changes)


def test_no_effect_against_five_precise_agreeing_studies_is_a_strong_challenge():
    cell = _cell(study_count=5, certainty="high")
    assert stakes.cell_state(cell) == stakes.AGREE_PRECISE
    found = stakes.stakes(_hypothesis(prediction="≈ 0"), cell, 5000, 1)
    zero = found.scenarios[0]
    assert zero.name == "zero" and zero.changes_understanding
    assert "strong challenge" in zero.note
    # a negligible result challenges agreeing studies whichever claim was tested
    directed = stakes.stakes(_hypothesis(), cell, 5000, 1).scenarios[0]
    assert "strong challenge" in directed.note


def test_too_few_confirmation_rows_say_so_apart_from_a_count_never_published():
    few = stakes.stakes(_hypothesis(), None, 3, 1)
    assert few.mde is None and few.confirmation_rows == 3
    assert "too few" in few.sign_error_note and "published" not in few.sign_error_note
    assert "published" in stakes.stakes(_hypothesis(), None, None, 1).sign_error_note
