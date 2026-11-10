import pytest

from logos_execution.report.contribution import contribution, contribution_findings, differences
from tests.report import support as s


def rule(direction: str, sesoi: float | None = None) -> dict:
    return {"direction": direction, "sesoi": sesoi, "metric": "linear_coefficient"}


def test_an_inconclusive_verdict_rules_out_effects_beyond_the_upper_end():
    text = contribution("inconclusive", s.estimate(0.1, -0.1, 0.3, 0.4), rule("> 0"))
    assert text is not None
    assert "rules out effects larger than 0.3." in text
    assert "-0.1" not in text


def test_a_verdict_that_is_not_inconclusive_has_no_such_sentence():
    supported = s.estimate(0.2, 0.1, 0.3, 0.001)
    assert contribution("supported", supported, rule("> 0")) is None
    assert contribution("inconclusive", None, rule("> 0")) is None


def test_a_negative_prediction_is_bounded_on_the_lower_end():
    text = contribution("inconclusive", s.estimate(-0.1, -0.3, 0.1, 0.4), rule("< 0"))
    assert text is not None and "effects smaller than -0.3." in text and "0.1" not in text


@pytest.mark.parametrize("direction", ["!= 0", "≈ 0"])
def test_a_claim_in_either_direction_is_bounded_on_both_ends(direction):
    text = contribution("inconclusive", s.estimate(0.1, -0.1, 0.3, 0.4), rule(direction))
    assert text is not None
    assert "effects larger than 0.3 and effects smaller than -0.1" in text


def test_the_same_direction_below_the_margin_is_stated_without_a_difference_from_zero():
    text = contribution("inconclusive", s.estimate(0.04, -0.1, 0.3, 0.4), rule("> 0", 0.07))
    assert text is not None
    assert "smaller than the margin 0.07" in text and "zero" not in text
    reaching = contribution("inconclusive", s.estimate(0.09, -0.1, 0.3, 0.4), rule("> 0", 0.07))
    assert reaching is not None and "margin" not in reaching
    opposite = contribution("inconclusive", s.estimate(-0.04, -0.3, 0.1, 0.4), rule("> 0", 0.07))
    assert opposite is not None and "margin" not in opposite


def test_a_result_the_rule_cannot_be_held_against_has_no_sentence():
    other = s.estimate(0.1, -0.1, 0.3, 0.4, metric="odds_ratio")
    assert contribution("inconclusive", other, rule("> 0")) is None
    off = s.estimate(0.5, -0.1, 0.3, 0.4)
    assert contribution("inconclusive", off, rule("> 0")) is None


SUMMARY = {
    "studies": 3,
    "population_differs": 2,
    "measures": ["correlation"],
    "designs": ["cohort", "cross_sectional"],
}


def test_a_prior_art_summary_gives_one_line_per_difference_and_a_scope_sentence():
    hypothesis = {"prior_art_summary": SUMMARY, "contribution_type": "extension"}
    lines = differences(hypothesis, "linear_coefficient")
    assert [line.split(":")[0] for line in lines] == ["Population", "Measure", "Design", "Scope"]
    assert "some of the prior studies" in lines[0]
    assert "correlation" in lines[1] and "linear_coefficient" in lines[1]
    assert "cohort, cross sectional" in lines[2]
    assert "type extension" in lines[3]
    assert not any(ch.isdigit() for line in lines for ch in line.replace("linear_coefficient", ""))


def test_a_difference_that_does_not_exist_has_no_line():
    same = {**SUMMARY, "population_differs": 0, "designs": []}
    lines = differences({"prior_art_summary": same}, "Correlation")
    assert [line.split(":")[0] for line in lines] == ["Scope"]
    assert (
        "all of the prior"
        in differences({"prior_art_summary": {**SUMMARY, "population_differs": 3}}, None)[0]
    )


def test_a_hypothesis_without_a_prior_art_summary_gives_no_differences():
    assert differences({"contribution_type": "extension"}, "linear_coefficient") == []
    assert differences({"prior_art_summary": None}, "linear_coefficient") == []


def findings(hypothesis: dict) -> list[str]:
    return contribution_findings(hypothesis, differences(hypothesis, "linear_coefficient"))


def test_an_extension_without_differences_is_a_finding_and_with_them_it_passes():
    bare = {"contribution_type": "extension"}
    assert "lists how the run differs" in findings(bare)[0]
    assert findings({**bare, "prior_art_summary": SUMMARY}) == []  # positive control
    assert findings({"contribution_type": "replication"})
    assert findings({"contribution_type": "conflict_resolution"}) == []


def test_a_differences_list_without_its_scope_sentence_is_a_finding():
    assert "scope" in contribution_findings({}, ["Population: some differ."])[0]


@pytest.mark.parametrize("kind", ["researcher", "instrument"])
def test_a_true_gap_margin_from_the_researcher_or_an_instrument_passes(kind):
    assert (
        findings({"contribution_type": "true_gap", "decision_rule": {"sesoi_source_kind": kind}})
        == []
    )


@pytest.mark.parametrize("rule_", [{"sesoi_source_kind": "convention"}, {}, None])
def test_a_true_gap_margin_from_elsewhere_is_a_finding(rule_):
    (found,) = findings({"contribution_type": "true_gap", "decision_rule": rule_})
    assert "researcher or from an instrument" in found
