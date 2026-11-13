"""The guard for a change score regressed on its own start, on dictionaries of software engineering,
AI and machine learning columns: every real pair is caught and a dose or a plain level is not."""

import pytest

from logos_hypothesis.column_logic import REGRESSION, risks


def _risk(exposure: str, outcome: str) -> bool:
    dictionary = {c: {"column": c} for c in (exposure, outcome)}
    found = risks({"exposure": [exposure], "outcome": [outcome]}, dictionary, set())
    return any(kind == REGRESSION for kind, _ in found)


STARTS_OF_A_CHANGE = [
    # software engineering
    ("bug_count_baseline", "bug_count_delta"),
    ("coverage_before", "coverage_change"),
    ("pre_release_latency_ms", "latency_ms_diff"),
    ("review_time_start", "review_time_change"),
    ("score_baseline", "score_change"),
    # AI
    ("accuracy_baseline", "accuracy_gain"),
    ("initial_f1", "f1_improvement"),
    ("bleu_pre", "bleu_delta"),
    ("start_elo", "elo_change"),
    # machine learning
    ("auc_before_tuning", "auc_gain"),
    ("baseline_rmse", "rmse_diff"),
    ("prior_recall", "recall_improvement"),
    ("loss_initial", "loss_delta"),
]

NOT_A_START = [
    # a dose of the thing the outcome gains from
    ("therapy_hours", "therapy_gain"),
    ("review_hours", "review_gain"),
    # another measure
    ("baseline_weight_kg", "sbp_change_mmhg"),
    ("commit_count", "code_coverage_change"),
    ("team_size", "velocity_delta"),
    ("training_hours", "accuracy_gain"),
    ("gpu_count", "accuracy_improvement"),
    ("learning_rate", "auc_gain"),
    ("information_ratio", "information_gain"),
    # the word names the thing measured, so the outcome is no change score
    ("baseline_failure_rate", "change_failure_rate"),
    ("lines_baseline", "diff_lines"),
    ("train_loss", "val_loss"),
    # different starts of different measures
    ("therapy_score", "recovery_score_change"),
]


@pytest.mark.parametrize(("exposure", "outcome"), STARTS_OF_A_CHANGE)
def test_a_change_score_on_its_own_start_is_a_risk(exposure, outcome):
    assert _risk(exposure, outcome)


@pytest.mark.parametrize(("exposure", "outcome"), NOT_A_START)
def test_a_column_that_is_not_the_start_of_the_change_is_not_a_risk(exposure, outcome):
    assert not _risk(exposure, outcome)


def test_the_guard_uses_only_the_words_of_the_name_and_its_meaning():
    named = {"column": "recovery", "meaning": "change in recovery from admission"}
    dictionary = {"recovery": named, "recovery_baseline": {"column": "recovery_baseline"}}
    variables = {"exposure": ["recovery_baseline"], "outcome": ["recovery"]}
    assert [k for k, _ in risks(variables, dictionary, set())] == [REGRESSION]
