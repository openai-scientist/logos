"""A fit that separates on a rare level of a categorical covariate is fitted again by the same
family after the level is merged, only when the plan registers the branch."""

import dataclasses

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily, Fallback, IndexedExperiment

from logos_analysis.program import estimate_program, run_program
from logos_analysis.registry import Analysis
from logos_analysis.registry.contract import version_of
from tests.helpers import experiment

N = 400


def _row(**changes) -> IndexedExperiment:
    values = {
        "family": "logistic_regression",
        "outcome": ["event"],
        "exposure": ["x"],
        "covariates": ["site"],
        "reference_level": None,
        "event_level": "Yes",
        "rows": "all",
    }
    return experiment(**{**values, **changes})


def _analysis(merge_rare_below=None, **changes) -> Analysis:
    rng = np.random.default_rng(5)
    x = rng.normal(size=N)
    event = np.where(rng.random(N) < 0.5, "Yes", "No")
    site = np.where(rng.random(N) < 0.5, "a", "b").astype(object)
    site[:6], event[:6] = "rare", "No"  # no event in this level: its coefficient separates
    site[6:12], event[6:12] = "small", np.array(["No", "Yes"] * 3)
    frame = pd.DataFrame({"event": event, "x": x, "site": site})
    levels = {"event": ["No", "Yes"], "site": ["a", "b", "rare", "small"]}
    return Analysis(_row(**changes), frame, levels, 1, merge_rare_below=merge_rare_below)


def test_a_plan_without_the_branch_keeps_the_separation():
    assert estimate_program(_analysis()) == "separation"


def test_the_rare_levels_are_merged_and_the_same_family_is_fitted_again():
    run = run_program(_analysis(merge_rare_below=10))
    assert not isinstance(run.result, str)
    assert run.merged == ("site",) and run.fallback is None
    assert set(run.analysis.frame["site"]) == {"a", "b", "rare + small"}
    assert run.analysis.levels["site"] == ["a", "b", "rare + small"]


def test_the_merge_comes_before_the_declared_fallback():
    fallback = [Fallback(when="separation", use=AnalysisFamily.chi_square)]
    run = run_program(_analysis(merge_rare_below=10, fallbacks=fallback))
    assert run.fallback is None and run.merged == ("site",)
    # positive control: without the branch the same fallback answers
    assert run_program(_analysis(fallbacks=fallback)).fallback == AnalysisFamily.chi_square


def test_the_first_level_is_the_reference_and_is_not_merged():
    analysis = _analysis(merge_rare_below=10)
    levels = {**analysis.levels, "site": ["rare", "a", "b", "small"]}
    run = run_program(dataclasses.replace(analysis, levels=levels))
    assert "rare" in set(run.analysis.frame["site"])


def test_a_merge_that_cannot_help_ends_in_the_reason():
    analysis = _analysis(merge_rare_below=2)  # no level is under two rows
    assert run_program(analysis).result == "separation" and run_program(analysis).merged == ()


def test_the_version_of_the_regression_families_records_the_changed_method():
    assert version_of(AnalysisFamily.linear_regression) == 3
    assert version_of(AnalysisFamily.logistic_regression) == 3
