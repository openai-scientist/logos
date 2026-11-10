import json
from pathlib import Path

from logos_contract import DatasetSnapshot
from logos_contract.handoff import content_hash

SNAPSHOT = Path(__file__).parents[3] / "eval" / "fixtures" / "so2025" / "dataset_snapshot.json"


def test_a_snapshot_without_sensitive_columns_keeps_its_old_hash():
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    plain = DatasetSnapshot.model_validate(data)
    marked = DatasetSnapshot.model_validate({**data, "sensitive_columns": {"Age": "health"}})
    assert "sensitive_columns" not in data
    assert content_hash(plain) != content_hash(marked)
    plan = json.loads((SNAPSHOT.parent / "analysis_plan.json").read_text(encoding="utf-8"))
    assert plan["pinned"][plain.id] == content_hash(plain)
