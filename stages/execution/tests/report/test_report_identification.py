"""The identification of each main verdict: robust or fragile against the strongest measured
covariate, not assessed without a block, and one grade point lost only by a causal claim that is
fragile."""

import copy
import re

from logos_contract.artifacts.experiment_result import HypothesisVerdict

from logos_execution import judging
from logos_execution.report import render
from logos_execution.report.evalue import Contrast
from logos_execution.report.grade import identification
from tests.report import support as s

#: The sealed numbers of the sensitivity block tests: RV_q,alpha 0.19 against the bound of age,
#: whose larger partial R2 (with the outcome) is 0.2; the bound of site is a gap.
SEALED = {
    "linear": {
        "estimate": 0.8,
        "se": 0.1,
        "dof": 990,
        "t": 8.0,
        "partial_r2": 0.06,
        "rv_q": 0.24,
        "rv_qa": 0.19,
        "bounds": [
            {
                "covariate": "age",
                "r2dz_x": 0.1,
                "r2yz_dx": 0.2,
                "adjusted_estimate": 0.5,
                "adjusted_se": 0.1,
                "adjusted_lower": 0.3,
                "adjusted_upper": 0.7,
                "reaches_zero": False,
                "ci_includes_zero": False,
            },
            {"covariate": "site", "gap": "the covariate explains too much of the exposure"},
        ],
        "largest": "age",
    },
    "without": {
        "fits": [
            {"covariate": "age", "value": 0.7, "ci_low": 0.45, "ci_high": 0.95},
            {"covariate": "site", "value": 0.78, "ci_low": 0.55, "ci_high": 1.0},
        ]
    },
}
CONTRAST = {"H1": Contrast("exposure at b compared with a", 1.0)}
FRAGILE_POINT = "fragile identification: an unmeasured confounder as strong as age could remove"


def robust_sealed():
    """The same block with a robustness value far above the bound of age."""
    sealed = copy.deepcopy(SEALED)
    sealed["linear"]["rv_q"] = 0.7
    sealed["linear"]["rv_qa"] = 0.6
    return sealed


def judged(monkeypatch, sealed, claim_type="causal"):
    results = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED, unmeasured_confounding=sealed),
        "H2-main": s.result("H2-main", "H2", s.estimate(0.1, 0.06, 0.14, 0.001)),
        "H3-main": s.result("H3-main", "H3", None),
    }
    stored = {}
    plan = s.plan()
    next(h for h in plan.hypotheses if h["id"] == "H1")["claim_type"] = claim_type
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: s.snapshot())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None, CONTRAST)
    return stored


def main_of(stored, hypothesis_id="H1"):
    return next(
        v
        for v in stored["verdicts"]
        if v["hypothesis_id"] == hypothesis_id and v["experiment_id"].endswith("-main")
    )


def grade_of(stored):
    return stored["grades"]["H1-main"]


def test_a_causal_claim_below_the_benchmark_loses_one_point(monkeypatch):
    fragile = judged(monkeypatch, SEALED)
    robust = judged(monkeypatch, robust_sealed())
    found = main_of(fragile)["identification"]
    assert found["status"] == "fragile"
    assert found["covariate"] == "age"
    assert "as strong as age" in found["reason"]
    assert (found["robustness_value"], found["benchmark_r2"]) == (0.19, 0.2)
    assert grade_of(fragile)["points"] == grade_of(robust)["points"] - 1
    assert sum(FRAGILE_POINT in r for r in grade_of(fragile)["reasons"]) == 1
    assert not any(FRAGILE_POINT in r for r in grade_of(robust)["reasons"])


def test_the_same_numbers_on_an_association_claim_cost_no_point(monkeypatch):
    fragile = judged(monkeypatch, SEALED, claim_type="association")
    robust = judged(monkeypatch, robust_sealed(), claim_type="association")
    assert main_of(fragile)["identification"]["status"] == "fragile"  # reported all the same
    assert grade_of(fragile) == grade_of(robust)
    assert not any("identification" in r for r in grade_of(fragile)["reasons"])


def test_a_prediction_claim_is_not_assessed_and_costs_no_point(monkeypatch):
    stored = judged(monkeypatch, SEALED, claim_type="prediction")
    robust = judged(monkeypatch, robust_sealed(), claim_type="prediction")
    assert main_of(stored)["identification"]["status"] == "not_assessed"
    assert grade_of(stored) == grade_of(robust)


def test_a_block_not_computed_is_not_assessed_and_costs_no_point(monkeypatch):
    stored = judged(monkeypatch, None)
    robust = judged(monkeypatch, robust_sealed())
    found = main_of(stored)["identification"]
    assert found["status"] == "not_assessed"
    assert found["reason"].startswith("not assessed: ")
    assert "covariate" not in found
    assert grade_of(stored)["points"] == grade_of(robust)["points"]
    # every main verdict carries the word, the one without an estimate too
    assert main_of(stored, "H3")["identification"]["status"] == "not_assessed"


def test_a_large_robustness_value_is_robust_and_costs_no_point(monkeypatch):
    stored = judged(monkeypatch, robust_sealed())
    found = main_of(stored)["identification"]
    assert found["status"] == "robust"
    assert "as strong as age" in found["reason"] and "could not explain" in found["reason"]
    assert not any("identification" in r for r in grade_of(stored)["reasons"])
    # the words never call it robust: they give the share a hidden cause would need, the share of
    # the strongest adjusted column, and that the comparison sees only the adjusted columns
    assert not re.search(r"\brobust\b", found["reason"])
    assert "the strongest adjusted column, age" in found["reason"]
    assert "a column left out of the adjustment may be a stronger cause" in found["reason"]


def test_the_strongest_covariate_is_the_one_with_the_largest_bound():
    sealed = copy.deepcopy(SEALED)
    sealed["linear"]["bounds"][1] = {**sealed["linear"]["bounds"][0], "covariate": "site"}
    sealed["linear"]["bounds"][1].update(r2dz_x=0.3, r2yz_dx=0.05)
    sealed["linear"]["rv_qa"] = 0.25  # above the bound of age, below that of site
    found = identification(
        {"status": "computed", "robustness": {"status": "computed", **sealed["linear"]}}
    )
    assert (found["status"], found["covariate"], found["benchmark_r2"]) == ("fragile", "site", 0.3)


def test_no_bound_or_an_interval_at_zero_is_not_assessed():
    linear = copy.deepcopy(SEALED["linear"])
    linear["bounds"] = [linear["bounds"][1]]  # only the gap is left
    block = {"status": "computed", "robustness": {"status": "computed", **linear}}
    assert identification(block)["status"] == "not_assessed"
    assert "no measured covariate" in identification(block)["reason"]
    linear = copy.deepcopy(SEALED["linear"])
    linear["rv_qa"] = 0.0
    block = {"status": "computed", "robustness": {"status": "computed", **linear}}
    assert identification(block)["status"] == "not_assessed"
    assert "already holds zero" in identification(block)["reason"]


def test_the_word_fits_the_wire_verdict_and_the_report_prints_it(monkeypatch):
    stored = judged(monkeypatch, SEALED)
    verdict = main_of(stored)
    wire = HypothesisVerdict.model_validate(
        {
            "hypothesis_id": "H1",
            "verdict": "supported",
            "reason": "r",
            "analysis_ids": [],
            "comparison_ids": [],
            "identification": verdict["identification"],
        }
    )
    assert wire.identification is not None and wire.identification.status == "fragile"
    text = "\n".join(render._confounding_sensitivity_lines(verdict, "causal"))
    assert "- Identification: a hidden cause would have to explain 19% of what" in text
    assert "so an unmeasured confounder as strong as age could explain the estimate away" in text
