"""The sensitivity block of each main verdict: every main verdict carries one, its numbers come
from the calculators, a result with nothing to read says why, and no verdict or flag reads it."""

import copy

import pytest
from logos_analysis.confounding import observed_covariate_evalue

from logos_execution import judging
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
    monkeypatch.setattr(judging, "line_is_poor", lambda _ws, _hid: None)
    judging.judge_results(None, contrasts)
    return stored


def block_of(stored, hypothesis_id="H1"):
    verdict = next(
        v
        for v in stored["verdicts"]
        if v["hypothesis_id"] == hypothesis_id and v["experiment_id"].endswith("-main")
    )
    return verdict["confounding_sensitivity"]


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
