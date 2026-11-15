"""The sensitivity block of each main verdict: every main verdict carries one, its numbers come
from the calculators, a result with nothing to read says why, and no verdict or flag reads it."""

import copy

import pytest
from logos_analysis.confounding import observed_covariate_evalue

from logos_execution import judging
from logos_execution.report import render
from logos_execution.report.evalue import Contrast
from tests.report import support as s

FITS = [
    {"covariate": "age", "value": 0.7, "ci_low": 0.45, "ci_high": 0.95},
    {"covariate": "site", "value": 0.78, "ci_low": 0.55, "ci_high": 1.0},
]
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
    "without": {"fits": FITS},
}
CONTRAST = {"H1": Contrast("exposure at b compared with a", 1.0)}


def judged(monkeypatch, sealed, contrasts=None, h2=None, claim_types=None):
    results = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED, unmeasured_confounding=sealed),
        "H2-main": s.result(
            "H2-main", "H2", s.estimate(0.1, 0.06, 0.14, 0.001), unmeasured_confounding=h2
        ),
        "H3-main": s.result("H3-main", "H3", None),
    }
    stored = {}
    plan = s.plan()
    for hypothesis in plan.hypotheses:
        hypothesis["claim_type"] = (claim_types or {}).get(
            hypothesis["id"], hypothesis["claim_type"]
        )
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: s.snapshot())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None, contrasts)
    return stored


def block_of(stored, hypothesis_id="H1"):
    verdict = next(
        v
        for v in stored["verdicts"]
        if v["hypothesis_id"] == hypothesis_id and v["experiment_id"].endswith("-main")
    )
    return verdict["confounding_sensitivity"]


def test_every_main_verdict_carries_the_block(monkeypatch):
    stored = judged(monkeypatch, SEALED, CONTRAST)
    mains = [v for v in stored["verdicts"] if v["experiment_id"].endswith("-main")]
    assert {v["hypothesis_id"] for v in mains} == {"H1", "H2", "H3"}
    for verdict in mains:
        assert verdict["confounding_sensitivity"]["status"] in ("computed", "not_computed")
    others = [v for v in stored["verdicts"] if not v["experiment_id"].endswith("-main")]
    assert all("confounding_sensitivity" not in v for v in others)


def test_the_numbers_are_the_calculators_values(monkeypatch):
    block = block_of(judged(monkeypatch, SEALED, CONTRAST))
    assert block["status"] == "computed"
    assert block["robustness"]["rv_q"] == 0.24
    assert block["robustness"]["largest"] == "age"
    benchmark = block["benchmark_evalue"]
    assert benchmark["measure"] == "smd"
    # the outcome SD of the result is 2.0 and the contrast is 1, so d = limit / 2
    want = {
        f["covariate"]: observed_covariate_evalue(
            "smd", 0.6 / 2, 1.0 / 2, f["ci_low"] / 2, f["ci_high"] / 2
        )
        for f in FITS
    }
    assert {v["covariate"]: v["evalue"] for v in benchmark["by_covariate"]} == pytest.approx(want)
    assert benchmark["largest"]["evalue"] == pytest.approx(max(want.values()))


def test_a_main_verdict_with_nothing_to_read_says_why(monkeypatch):
    stored = judged(monkeypatch, None)
    assert block_of(stored)["robustness"]["reason"] == "the result carries no sensitivity numbers"
    assert block_of(stored, "H3")["robustness"]["reason"] == "the program has no estimate"
    assert block_of(stored, "H2")["benchmark_evalue"]["reason"] == (
        "the result carries no sensitivity numbers"
    )
    assert {block_of(stored, h)["status"] for h in ("H1", "H2", "H3")} == {"not_computed"}


def test_an_association_claim_gets_a_computed_block(monkeypatch):
    # H2 is an association claim with covariates; give it the sealed numbers of H1
    stored = judged(monkeypatch, SEALED, {"H1": CONTRAST["H1"], "H2": CONTRAST["H1"]}, h2=SEALED)
    block = block_of(stored, "H2")
    assert block["status"] == "computed"
    assert block["robustness"]["rv_q"] == 0.24
    assert block["benchmark_evalue"]["status"] == "computed"


def test_a_prediction_claim_stays_not_computed_with_its_reason(monkeypatch):
    stored = judged(
        monkeypatch, SEALED, {"H2": CONTRAST["H1"]}, h2=SEALED, claim_types={"H2": "prediction"}
    )
    block = block_of(stored, "H2")
    assert block["status"] == "not_computed"
    assert "prediction claim" in block["robustness"]["reason"]
    assert "prediction claim" in block["benchmark_evalue"]["reason"]


def test_the_confounding_evalue_of_an_association_claim_needs_its_contrast(monkeypatch):
    with_contrast = judged(monkeypatch, SEALED, {"H2": CONTRAST["H1"]}, h2=SEALED)
    without = judged(monkeypatch, SEALED, None, h2=SEALED)
    assert with_contrast["evalues"]["H2"]["point"] > 1
    assert "contrast" in without["evalues"]["H2"]["gap"]


def test_the_contrast_is_needed_for_the_benchmark_but_not_for_the_robustness_value(monkeypatch):
    block = block_of(judged(monkeypatch, SEALED, {"H1": None}))
    assert block["robustness"]["status"] == "computed"
    assert block["benchmark_evalue"]["status"] == "not_computed"
    assert "contrast" in block["benchmark_evalue"]["reason"]


def test_no_verdict_or_flag_changes_with_the_block_and_only_a_causal_grade_reads_it(monkeypatch):
    both = {"H1": CONTRAST["H1"], "H2": CONTRAST["H1"]}
    with_block = judged(monkeypatch, SEALED, both, h2=SEALED)
    # the same results with a sealed block that says the opposite: a planted bound at zero
    planted = copy.deepcopy(SEALED)
    planted["linear"]["rv_q"] = planted["linear"]["rv_qa"] = 0.0
    planted["linear"]["bounds"][0].update(adjusted_estimate=-0.2, reaches_zero=True)
    other = judged(monkeypatch, planted, both, h2=planted)
    without = judged(monkeypatch, None, both)

    def bare(stored):  # the certainty cell reads the grade
        return [
            {
                k: v
                for k, v in verdict.items()
                if k not in ("confounding_sensitivity", "identification", "certainty_cell")
            }
            for verdict in stored["verdicts"]
        ]

    assert bare(with_block) == bare(other) == bare(without)
    assert with_block["flags"] == other["flags"] == without["flags"]
    # H2 is an association claim: its grade does not read the block
    assert with_block["grades"]["H2-main"] == other["grades"]["H2-main"]
    assert other["grades"] == without["grades"]  # neither block is assessed
    # H1 is causal and the block of SEALED is fragile against age: one point
    fragile = with_block["grades"]["H1-main"]["points"]
    assert fragile == without["grades"]["H1-main"]["points"] - 1
    # positive control: the blocks themselves do differ
    assert block_of(with_block) != block_of(other)
    assert block_of(with_block, "H2") != block_of(other, "H2")
    assert block_of(with_block, "H2")["status"] == "computed"


def lines_of(monkeypatch, sealed):
    stored = judged(monkeypatch, sealed, CONTRAST)
    verdict = next(v for v in stored["verdicts"] if v["hypothesis_id"] == "H1")
    return "\n".join(render._confounding_sensitivity_lines(verdict, "causal"))


def test_the_report_states_the_block_in_plain_words(monkeypatch):
    text = lines_of(monkeypatch, SEALED)
    assert (
        "Unmeasured confounding (the verdict does not use it; only the identification of a causal "
        "claim enters the grade)" in text
    )
    assert "explains 24.0% of the remaining variance of both the exposure and the outcome" in text
    assert "classical least-squares fit" in text
    assert "| age |" in text and "stays on the same side of zero" in text
    assert "not computed (the covariate explains too much of the exposure)" in text
    assert "The measured covariate that moves it most is age." in text
    assert "Observed-covariate E-value" in text and "By covariate: age" in text


def test_the_report_says_when_a_value_was_not_computed(monkeypatch):
    sealed = {
        "linear": {"gap": "the robustness value is given for linear regression, not x"},
        "without": {"gap": "no benchmark is given for the x family"},
    }
    text = lines_of(monkeypatch, sealed)
    assert "Not computed: " in text
    assert "linear regression, not x" in text and "no benchmark is given" in text


def test_a_planted_bound_that_crosses_zero_is_reported_as_crossing(monkeypatch):
    planted = copy.deepcopy(SEALED)
    planted["linear"]["bounds"][0].update(adjusted_estimate=-0.2, reaches_zero=True)
    assert "crosses zero" in lines_of(monkeypatch, planted)
    assert "crosses zero" not in lines_of(monkeypatch, SEALED)


def test_the_report_of_an_association_claim_speaks_of_the_association_after_adjustment(
    monkeypatch,
):
    contrasts = {"H1": CONTRAST["H1"], "H2": CONTRAST["H1"]}
    stored = judged(monkeypatch, SEALED, contrasts, h2=SEALED)
    verdict = next(
        v
        for v in stored["verdicts"]
        if v["hypothesis_id"] == "H2" and v["experiment_id"].endswith("-main")
    )
    text = "\n".join(render._confounding_sensitivity_lines(verdict, "association"))
    assert "would bring the association after adjustment to zero; 19.0% would make it" in text
    assert "exposure coefficient" not in text
    assert "Observed-covariate E-value" in text and "| age |" in text
    # positive control: the causal wording is unchanged
    causal = "\n".join(render._confounding_sensitivity_lines(verdict, "causal"))
    assert "would bring the exposure coefficient to zero" in causal
    assert "association after adjustment" not in causal
