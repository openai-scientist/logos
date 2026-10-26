import pytest
from logos_contract import JobResult

from logos_execution import calibration
from tests import builders as b


def job(value, p, control=None) -> JobResult:
    row = b.row("E1", b.estimate(value, value - 0.1, value + 0.1, p), negative_control=control)
    return JobResult(status="done", rows=[row], runner_version="r-1")


GOOD = (job(0.5, 0.001), job(-0.5, 0.001), job(0.0, 0.8, b.control(20, 2)))


def evaluate(planted, reverse, null, sign=1):
    return calibration.evaluate("E1", sign, 0.05, planted, reverse, null, 0.2, 20)


def failed(result) -> list[str]:
    return [c.name for c in result.checks if not c.passed]


def test_a_bundle_that_finds_the_plant_its_reverse_and_the_null_passes():
    result = evaluate(*GOOD)
    assert result.passed and failed(result) == []


def test_the_plant_must_be_found_in_the_predicted_direction():
    assert failed(evaluate(job(0.5, 0.001), job(-0.5, 0.001), GOOD[2], sign=-1)) == [
        "planted",
        "reversed",
    ]


def test_a_bundle_that_ignores_the_exposure_does_not_find_the_plant():
    result = evaluate(job(0.01, 0.9), GOOD[1], GOOD[2])
    assert not result.passed and failed(result) == ["planted"]


def test_a_bundle_with_reversed_coding_gives_the_wrong_sign_on_the_reverse_plant():
    result = evaluate(GOOD[0], job(0.5, 0.001), GOOD[2])
    assert failed(result) == ["reversed"]


@pytest.mark.parametrize("control", [b.control(20, 5), b.control(5, 0), None])
def test_the_null_fails_on_too_many_significant_runs_or_too_few_runs(control):
    result = evaluate(GOOD[0], GOOD[1], job(0.0, 0.8, control))
    assert failed(result) == ["null"]


def test_a_trial_that_did_not_finish_fails_its_check_and_says_why():
    broken = JobResult(status="failed_technical", error="ValueError in analyze", runner_version="")
    result = evaluate(broken, GOOD[1], GOOD[2])
    [planted] = [c for c in result.checks if c.name == "planted"]
    assert not planted.passed and "ValueError in analyze" in planted.detail


def test_a_two_sided_prediction_plants_a_positive_effect():
    assert calibration.predicted_sign(b.hypothesis(prediction="!= 0")) == 1
    assert calibration.predicted_sign(b.hypothesis(prediction="< 0")) == -1
    assert calibration.predicted_sign(None) == 1
