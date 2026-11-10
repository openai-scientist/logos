import numpy as np

from logos_eval.utility_bench import report


def _arm(correct: float, score: float = 1.0, flagged: float = 0.5, kept: float = 1.0):
    return {
        "conclusion": {"correct": correct, "abs_error": 0.1, "sign_error": None},
        "design": {"score": score, "checks": {c: None for c in report.CHECKS}},
        "hypotheses": {"bad_flagged": flagged, "good_kept": kept, "top_pick_sound": None},
    }


def _record(scenario: str, naive: dict, dataset: dict):
    return {
        "scenario": scenario,
        "actions": ["drop_covariate"],
        "reported": ["near_copy"],
        "arms": {"naive": naive, "dataset": dataset},
    }


def test_a_difference_that_holds_in_every_case_has_an_interval_above_zero():
    records = [_record("a", _arm(0.0), _arm(1.0)) for _ in range(40)]
    diff = report.difference(records, "conclusion", "correct", resamples=200)
    assert diff["mean"] == 1.0 and diff["low"] == 1.0 and diff["n"] == 40


def test_a_difference_that_flips_sign_between_cases_has_an_interval_that_holds_zero():
    better = [_record("a", _arm(0.0), _arm(1.0)) for _ in range(20)]
    worse = [_record("a", _arm(1.0), _arm(0.0)) for _ in range(20)]
    diff = report.difference(better + worse, "conclusion", "correct", resamples=300)
    assert diff["mean"] == 0.0 and diff["low"] < 0 < diff["high"]


def test_a_metric_that_is_undefined_in_a_case_leaves_the_case_out():
    records = [_record("a", _arm(0.0), _arm(1.0))]
    diff = report.difference(records, "hypotheses", "top_pick_sound", resamples=50)
    assert diff["n"] == 0 and np.isnan(diff["mean"])


def test_the_scenario_table_counts_the_cases_that_get_better_stay_and_get_worse():
    records = [
        _record("a", _arm(0.0), _arm(1.0)),
        _record("a", _arm(1.0), _arm(1.0)),
        _record("a", _arm(1.0), _arm(0.0)),
    ]
    entry = report.by_scenario(records)["a"]
    assert entry["conclusion"]["moves"] == {"better": 1, "same": 1, "worse": 1}
    assert entry["conclusion"]["correct"] == {"naive": 2 / 3, "dataset": 2 / 3}


def test_a_bar_is_not_met_when_the_dataset_arm_is_worse_on_clean_cases():
    defect = [_record("a", _arm(0.0, 0.5, 0.0), _arm(1.0, 1.0, 1.0)) for _ in range(30)]
    clean = [_record("clean", _arm(1.0), _arm(0.5)) for _ in range(30)]
    result = report.bars(defect + clean)
    assert all(v["met"] for v in result["defect_cases"].values())
    assert result["clean_cases"]["conclusion"]["met"] is False
    assert result["all_met"] is False


def test_a_bar_is_met_when_the_arms_do_the_same_on_clean_cases_and_better_elsewhere():
    defect = [_record("a", _arm(0.0, 0.5, 0.0), _arm(1.0, 1.0, 1.0)) for _ in range(30)]
    clean = [_record("clean", _arm(1.0), _arm(1.0)) for _ in range(30)]
    assert report.bars(defect + clean)["all_met"] is True


def test_the_actions_and_checks_that_fired_are_counted():
    records = [_record("a", _arm(0.0), _arm(1.0)) for _ in range(3)]
    assert report.actions_fired(records) == {"drop_covariate": 3}
    assert report.checks_reported(records) == {"near_copy": 3}
