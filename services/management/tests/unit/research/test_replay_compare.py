from logos_contract import JobResult

from management.research.replay import compare


def _row(experiment_id="E1", *, status="computed", reason=None, **estimate):
    values = {
        "metric": "mean_difference",
        "value": 0.5,
        "ci_low": 0.1,
        "ci_high": 0.9,
        "ci90_low": 0.2,
        "ci90_high": 0.8,
        "p_value": 0.03,
        "n_used": 40,
    } | estimate
    return {
        "experiment_id": experiment_id,
        "status": status,
        "reason": reason,
        "family": "mean_difference",
        "estimate": values if status == "computed" else None,
    }


def _result(*rows, mask="a" * 64, status="done", error=None):
    return JobResult.model_validate(
        {
            "status": status,
            "rows": list(rows),
            "runner_version": "1.0",
            "split_mask_sha256": mask,
            "error": error,
        }
    )


def test_identical_results_have_no_differences():
    assert compare(_result(_row()), _result(_row())) == {"E1": []}


def test_a_drift_below_one_billionth_relative_is_reproduced():
    drifted = _row(value=0.5 * (1 + 1e-12), p_value=0.03 * (1 - 1e-12))
    assert compare(_result(_row()), _result(drifted)) == {"E1": []}


def test_a_changed_p_value_is_one_difference():
    changed = _row(p_value=0.04)
    assert compare(_result(_row()), _result(changed)) == {"E1": ["p_value: 0.03 -> 0.04"]}


def test_a_row_missing_on_either_side_is_a_difference():
    source = _result(_row("E1"), _row("E2"))
    replay = _result(_row("E1"))
    assert compare(source, replay) == {"E1": [], "E2": ["row: present -> missing"]}
    assert compare(replay, source) == {"E1": [], "E2": ["row: missing -> present"]}


def test_a_changed_status_is_a_difference():
    replay = _row(status="not_computed", reason="too_few_rows")
    differences = compare(_result(_row()), _result(replay))["E1"]
    assert "status: computed -> not_computed" in differences
    assert "reason: None -> too_few_rows" in differences


def test_a_changed_split_mask_is_a_difference_of_every_record():
    result = compare(_result(_row(), mask="a" * 64), _result(_row(), mask="b" * 64))
    assert result == {"E1": [f"split_mask_sha256: {'a' * 64} -> {'b' * 64}"]}


def test_a_technical_failure_of_the_replay_fails_every_record():
    failed = _result(status="failed_technical", error="ValueError in prepare")
    assert compare(_result(_row("E1"), _row("E2")), failed) == {
        "E1": ["error: ValueError in prepare"],
        "E2": ["error: ValueError in prepare"],
    }
