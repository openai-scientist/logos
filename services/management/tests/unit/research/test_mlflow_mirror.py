"""The MLflow copy of a run keeps the confirmatory numbers sealed and holds no key (S2)."""

import json

import pytest
from mlflow import MlflowClient

from management.research import mlflow_mirror as mirror

RESULT = {"estimate": 0.4132, "ci_low": 0.21, "ci_high": 0.61, "family": "ols"}
LEAK = "sk-LEAKLEAK12345678"
BEARER = "Bearer abc123def456ghi"
LEASE = "Zq9Xk2LmPw7RtVb3NcYd8HsGf5JaEu1OiQ4WnTr6MxA"


@pytest.fixture(autouse=True)
def _file_store(monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3 gates the `file:` store


def written(client, run_id: str, suffix: str):
    exp = client.get_experiment_by_name("project/p1")
    runs = client.search_runs([exp.experiment_id], f"tags.`logos.key` = 'comp:{run_id}:{suffix}'")
    return runs[0].data


# split, whether the unseal came, whether the estimate must be on the run
ROWS = [
    pytest.param("confirmatory", False, False, id="confirmatory-before-unseal-has-no-metric"),
    pytest.param("confirmatory", True, True, id="confirmatory-after-unseal-has-the-metric"),
    pytest.param("robustness", False, False, id="robustness-before-unseal-has-no-metric"),
    pytest.param("exploration", False, True, id="exploration-has-the-metric-at-once"),
]


@pytest.mark.parametrize(("split", "unseal", "has_metric"), ROWS)
def test_metrics_follow_the_seal(tmp_path, split, unseal, has_metric):
    uri = tmp_path.as_uri()
    mirror.record_computation(
        uri,
        project_id="p1",
        run_id="r1",
        entry_id="e1",
        split=split,
        params={"lock_id": "L1"},
        result=RESULT,
    )
    if unseal:
        mirror.record_unseal(
            uri,
            project_id="p1",
            run_id="r1",
            entries=[{"entry_id": "e1", "kind": split, "result": RESULT}],
        )
    data = written(MlflowClient(uri), "r1", "e1")
    assert ("estimate" in data.metrics) is has_metric
    assert data.params["split"] == split and data.params["family"] == "ols"
    if has_metric:
        assert data.metrics["estimate"] == RESULT["estimate"]
        assert data.metrics["ci_high"] == RESULT["ci_high"]
    else:
        assert not data.metrics
        assert data.tags["logos.unsealed"] == "false"


def test_a_key_never_reaches_a_param_or_a_tag(tmp_path):
    uri = tmp_path.as_uri()
    mirror.record_computation(
        uri,
        project_id="p1",
        run_id="r1",
        entry_id="e1",
        split="exploration",
        params={"api_key": LEAK, "note": f"{BEARER} and {LEAK}", "memo": LEASE, "lock_id": "L1"},
        result=RESULT,
    )
    data = written(MlflowClient(uri), "r1", "e1")
    stored = json.dumps([data.params, data.tags])
    assert not any(secret in stored for secret in (LEAK, BEARER, LEASE, "abc123def456ghi"))
    assert data.params["api_key"] == mirror.REDACTED  # the control: the field was there
    assert data.params["lock_id"] == "L1"
