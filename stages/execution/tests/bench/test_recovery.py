"""The recovery bench: the registry and the judge rules on simulated data, gated by binomial
tests. The quick tests check the pieces; the `bench` test runs everything
(`task bench:recovery`)."""

import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from logos_analysis.registry import estimate
from logos_contract.artifacts import AnalysisFamily

from tests.bench import gates
from tests.bench.report import format_gate_table, write_report
from tests.bench.run import DEFAULT_NULL_SEEDS, DEFAULT_SEEDS, plan, run_bench
from tests.bench.scenarios import SIGNED, SURVEY_TRUTH, generate, scenarios, seed_for

FAMILIES = list(AnalysisFamily)
REPORT_FIELDS = {
    "family",
    "scenario",
    "seeds",
    "target_verdicts",
    "target_verdict_rates",
    "target_supported_rate",
    "target_not_computed",
    "null_rows_any_supported",
    "null_rows_any_supported_rate",
    "target_interval_covers_truth",
    "target_interval_coverage_rate",
    "gate",
}
PROJECT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT.parents[1] / ".cache" / "bench" / "recovery.json"


# --- gates on hand-made counts ------------------------------------------------------------------


def test_false_supported_passes_at_the_nominal_rate_and_fails_clearly_above_it():
    # alpha / 3 of 1000 seeds is about 17 rows.
    assert gates.false_supported(17, 1000).passed
    assert gates.false_supported(25, 1000).passed
    failed = gates.false_supported(45, 1000)
    assert not failed.passed
    assert failed.p_value < gates.P_FLOOR


def test_false_supported_does_not_punish_a_low_rate():
    assert gates.false_supported(0, 1000).passed


def test_familywise_gate_uses_alpha():
    assert gates.familywise(10, 200).passed
    assert not gates.familywise(30, 200).passed


def test_wrong_direction_allows_no_supported_row():
    assert gates.wrong_direction(0, 200).passed
    result = gates.wrong_direction(1, 200)
    assert not result.passed
    assert result.p_value is None


def test_confounder_adjusted_gate():
    assert gates.confounder_adjusted(5, 200).passed
    assert not gates.confounder_adjusted(30, 200).passed


def test_equivalence_needs_a_rate_of_ninety_percent():
    assert gates.equivalence(180, 200).passed
    assert not gates.equivalence(179, 200).passed


def test_survey_coverage_fails_only_when_coverage_is_clearly_low():
    assert gates.survey_coverage(190, 200).passed
    assert gates.survey_coverage(184, 200).passed
    assert not gates.survey_coverage(170, 200).passed
    assert gates.survey_coverage(200, 200).passed


@pytest.mark.parametrize("successes, trials", [(-1, 10), (11, 10), (0, 0)])
def test_counts_that_cannot_exist_are_rejected(successes, trials):
    with pytest.raises(ValueError):
        gates.false_supported(successes, trials)
    with pytest.raises(ValueError):
        gates.equivalence(successes, trials)


# --- seeds and scenarios ------------------------------------------------------------------------


def test_seed_is_the_crc32_of_the_name():
    assert seed_for("anova", "null", 7) == zlib.crc32(b"anova:null:7")


def test_seeds_are_the_same_in_every_process():
    code = (
        "from tests.bench.scenarios import seed_for;"
        "print(seed_for('mean_difference', 'null', 3), seed_for('pearson', 'positive', 0))"
    )
    expected = f"{seed_for('mean_difference', 'null', 3)} {seed_for('pearson', 'positive', 0)}"
    for hash_seed in ("0", "1", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(PROJECT)}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        assert done.stdout.strip() == expected


def test_scenario_lists():
    assert scenarios(AnalysisFamily.anova) == ["null", "positive"]
    assert scenarios(AnalysisFamily.pearson) == ["null", "positive", "reverse"]
    assert scenarios(AnalysisFamily.linear_regression)[3:] == [
        "confounded",
        "confounded_unadjusted",
    ]
    assert scenarios(AnalysisFamily.mean_difference)[3:] == ["equivalence", "survey"]
    assert all(("reverse" in scenarios(f)) == (f in SIGNED) for f in FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_generates_three_primary_rows_that_estimate(family):
    case = generate(family, "positive", seed_for(family.value, "positive", 0))
    assert len(case.analyses) == len(case.hypotheses) == 3
    assert [a.row.experiment_id for a in case.analyses] == ["E1", "E2", "E3"]
    assert all(a.row.role == "primary" and a.row.family == family for a in case.analyses)
    for analysis in case.analyses:
        assert estimate(analysis).n_used == len(analysis.frame)


def test_generation_is_repeatable_and_seed_dependent():
    first = generate(AnalysisFamily.pearson, "null", 11)
    again = generate(AnalysisFamily.pearson, "null", 11)
    other = generate(AnalysisFamily.pearson, "null", 12)
    assert first.analyses[0].frame.equals(again.analyses[0].frame)
    assert not first.analyses[0].frame.equals(other.analyses[0].frame)


def test_fisher_uses_the_small_sample():
    assert len(generate(AnalysisFamily.fisher_exact, "null", 1).analyses[0].frame) == 120
    assert len(generate(AnalysisFamily.chi_square, "null", 1).analyses[0].frame) == 1400


def test_the_confounded_spec_adjusts_only_in_the_adjusted_scenario():
    adjusted = generate(AnalysisFamily.linear_regression, "confounded", 1).analyses[0]
    unadjusted = generate(AnalysisFamily.linear_regression, "confounded_unadjusted", 1).analyses[0]
    assert adjusted.row.covariates == ["z"]
    assert unadjusted.row.covariates == []


def test_the_equivalence_scenario_predicts_zero_with_a_margin():
    case = generate(AnalysisFamily.mean_difference, "equivalence", 1)
    assert {h.prediction for h in case.hypotheses} == {"≈ 0"}
    assert {h.equivalence_margin for h in case.hypotheses} == {0.2}


def test_the_survey_scenario_carries_a_design_aligned_with_the_rows():
    case = generate(AnalysisFamily.mean_difference, "survey", 1)
    target = case.analyses[0]
    assert case.truth == pytest.approx(0.19) == SURVEY_TRUTH
    assert target.design is not None
    assert len(target.design.weight) == len(target.design.strata) == len(target.frame)
    assert np.isclose(target.design.weight.mean(), 1.0, atol=0.1)


# --- a small run --------------------------------------------------------------------------------


def test_the_null_scenario_gets_the_larger_seed_count():
    jobs = plan([AnalysisFamily.pearson], null_seeds=9, seeds=4)
    assert jobs == [("pearson", "null", 9), ("pearson", "positive", 4), ("pearson", "reverse", 4)]


def test_a_five_seed_run_of_two_families_fills_every_report_field(tmp_path):
    families = [AnalysisFamily.mean_difference, AnalysisFamily.pearson]
    report = run_bench(families, null_seeds=5, seeds=5)
    assert {"settings", "elapsed_seconds", "passed", "gates_failed", "results"} <= set(report)
    assert len(report["results"]) == 3 + 5
    for entry in report["results"]:
        assert set(entry) == REPORT_FIELDS
        assert entry["seeds"] == 5
        assert sum(entry["target_verdicts"].values()) == 5
    gated = {(e["family"], e["scenario"]) for e in report["results"] if e["gate"]}
    assert ("mean_difference", "survey") in gated
    assert ("pearson", "reverse") in gated
    survey = next(e for e in report["results"] if e["scenario"] == "survey")
    assert survey["target_interval_covers_truth"] <= 5
    out = tmp_path / "nested" / "recovery.json"
    write_report(report, out)
    assert out.read_text(encoding="utf-8").endswith("}\n")
    assert "pearson" in format_gate_table(report)


# --- the full bench -----------------------------------------------------------------------------


@pytest.mark.bench
def test_the_registry_and_the_judge_pass_every_recovery_gate():
    null_seeds = int(os.environ.get("LOGOS_BENCH_NULL_SEEDS", DEFAULT_NULL_SEEDS))
    seeds = int(os.environ.get("LOGOS_BENCH_SEEDS", DEFAULT_SEEDS))
    report = run_bench(sorted(FAMILIES, key=lambda f: f.value), null_seeds, seeds)
    write_report(report, REPORT_PATH)
    table = format_gate_table(report)
    print("\n" + table)
    assert report["passed"], f"gates failed: {report['gates_failed']}\n{table}"
