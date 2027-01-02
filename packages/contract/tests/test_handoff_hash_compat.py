import json
from pathlib import Path

from logos_contract import DatasetSnapshot
from logos_contract.handoff import content_hash
from logos_contract.handoff_dataset import SensitivityRequest

SNAPSHOT = Path(__file__).parents[3] / "eval" / "fixtures" / "so2025" / "dataset_snapshot.json"


def test_a_sensitivity_request_with_no_rule_keeps_the_hash_of_one_saved_before_the_field():
    request = {"id": "mnar:x", "column": "x", "kind": "missing_not_at_random", "reason": "empty"}
    plain = SensitivityRequest.model_validate(request)
    assert "rule" not in plain.model_dump(mode="json")
    ruled = SensitivityRequest.model_validate({**request, "rule": {"kind": "range", "params": {}}})
    assert ruled.model_dump(mode="json")["rule"]["kind"] == "range"  # positive control
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    with_request = DatasetSnapshot.model_validate({**snapshot, "sensitivity_requests": [request]})
    assert "rule" not in with_request.model_dump(mode="json")["sensitivity_requests"][0]


def test_a_snapshot_without_sensitive_columns_keeps_its_old_hash():
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    plain = DatasetSnapshot.model_validate(data)
    marked = DatasetSnapshot.model_validate({**data, "sensitive_columns": {"Age": "health"}})
    assert "sensitive_columns" not in data
    assert content_hash(plain) != content_hash(marked)
    plan = json.loads((SNAPSHOT.parent / "analysis_plan.json").read_text(encoding="utf-8"))
    assert plan["pinned"][plain.id] == content_hash(plain)
