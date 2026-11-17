"""A margin the researcher stated on one scale and code converted to the scale the test reads is
compared on both scales when the result has an estimate on the researcher's scale. When the two
place the effect differently against the margin, the claim says both places, never that the effect
reaches the margin, costs a grade point and sends the plan back. The case is cont10 H2: 5
percentage points on the share of >50K, a log odds ratio of 0.2565 at a share of 24.1%."""

from logos_execution.report.assessment import assess
from logos_execution.report.headline import headline
from logos_execution.report.judge import scale_disagreement
from tests.report import support as s
from tests.report.test_report_claims import judged

STATED = {"value": 5.0, "unit": "percentage points", "event": ">50K", "share": 0.241}
RULE = {
    "alpha": 0.05,
    "direction": "> 0",
    "metric": "log_odds_ratio",
    "sesoi": 0.2565,
    "sesoi_stated": STATED,
}
LOG_ODDS = {"metric": "log_odds_ratio", "value": 0.3617, "ci_low": 0.3439, "ci_high": 0.3796}
#: The average marginal effect of the same bundle: its interval holds 5 points.
ACROSS = {"kind": "derivative", "value": 0.05136, "ci_low": 0.04925, "ci_high": 0.05348}
#: The same estimate with an interval wholly above 5 points: the scales agree.
ABOVE = {**ACROSS, "ci_low": 0.0505}
COMPUTED = {"state": "computed", "code": None, "reason": None}


def _headline(effect, rule=RULE, **verdict):
    layered = {"verdict": "supported", **verdict}
    layered["assessment"] = assess(COMPUTED, "supported", needs_margin=True)
    hypothesis = {"decision_rule": rule, "rivals": [], "claim_type": "association"}
    return headline(layered, hypothesis, {"estimate": LOG_ODDS, "marginal_effect": effect})


def test_cont10_h2_does_not_say_larger_than_the_margin_when_the_scales_disagree():
    found = _headline(ACROSS)
    assert found["size"] == "not_settled"
    assert "larger than the margin" not in found["text"]
    assert "lies above the margin of 0.2565" in found["text"]
    assert "5 percentage points on the share of >50K" in found["text"]
    assert "5.14 points, 95% interval [4.92, 5.35] (computed once)" in found["text"]
    assert "lies across the margin of 5 points" in found["text"]
    assert "The two scales disagree about the size" in found["text"]
    # positive control: when the researcher's scale places it above the margin too, it is above
    agree = _headline(ABOVE)
    assert agree["size"] == "above_margin" and "larger than the margin" in agree["text"]
    assert "on the scale of the margin (5 percentage points on the share of >50K)" in agree["text"]


def test_without_the_stated_scale_or_its_estimate_nothing_is_compared():
    plain = {k: v for k, v in RULE.items() if k != "sesoi_stated"}
    result = {"estimate": LOG_ODDS, "marginal_effect": ACROSS}
    assert scale_disagreement(plain, result) is None
    assert scale_disagreement(RULE, {"estimate": LOG_ODDS}) is None
    # positive control
    assert scale_disagreement(RULE, result) is not None


def _judged(monkeypatch, effect):
    item = s.plan_json()["hypotheses"][0]
    rule = {**item["decision_rule"], "sesoi_stated": STATED}
    main = s.result("H1-main", "H1", s.SUPPORTED, marginal_effect=effect)
    return judged(monkeypatch, over={"decision_rule": rule}, extra={"H1-main": main})


def test_scales_that_disagree_flag_the_claim_cost_a_point_and_revise_the_plan(monkeypatch):
    # H1 of the fixture: 0.8 [0.6, 1.0] above a margin of 0.5; on the stated scale 5 points
    verdict, got = _judged(monkeypatch, ACROSS)
    agree, agreed = _judged(monkeypatch, ABOVE)
    assert "scales_disagree" in verdict["flags"]
    assert verdict["scale_note"] in got["reasons"]
    assert got["points"] == agreed["points"] - 1
    assert verdict["next_step"] == "revise_plan"
    assert "the flag scales_disagree changes it to revise_plan" in verdict["next_step_note"]
    # the verdict word stays the locked table's
    assert verdict["verdict"] == agree["verdict"] == "supported"
    # positive control: the scales agree, so nothing is flagged and the step is the table's
    assert "scales_disagree" not in agree["flags"] and agree["next_step"] == "write_paper"


def test_a_verdict_that_changes_at_half_the_margin_leads_with_that_limit():
    # cont10 H1: trivial at the margin of 1, supported at half of it, and seen before
    moving = {"half": "supported", "half_sesoi": 0.5, "double": "trivial", "double_sesoi": 2.0}
    seen = {"earlier_runs": 8, "run_ids": ["r1"]}
    rule = {"alpha": 0.05, "direction": "> 0", "metric": "linear_coefficient", "sesoi": 1.0}
    hypothesis = {"decision_rule": rule, "rivals": [], "claim_type": "association"}
    estimate = {"metric": "linear_coefficient", "value": 0.71, "ci_low": 0.633, "ci_high": 0.787}

    def read(sensitivity):
        layered = {"verdict": "trivial", "not_fresh": seen, "sesoi_sensitivity": sensitivity}
        layered["assessment"] = assess(COMPUTED, "trivial", not_fresh=True, needs_margin=True)
        return headline(layered, hypothesis, {"estimate": estimate})

    found = read({**moving, "stable": False})
    assert found["limit"] == "margin_sensitive"
    assert (
        "The verdict rests on the margin: at half the margin (0.5) it would be supported, so "
        "where the margin was put decides the word." in found["text"]
    )
    # positive control: a word that holds at half and at double leaves the next limit first
    held = read({**moving, "half": "trivial", "stable": True})
    assert held["limit"] == "seen_before"
