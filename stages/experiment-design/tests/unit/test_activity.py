import pytest

from logos_experiment_design.contracts import WorkflowError
from tests.support.stores import store as make_store


def test_activity_records_payload_and_rejects_unknown_type(tmp_path):
    store = make_store(tmp_path)
    store.activity(
        "experiment_design.resources.surveyed", actor="surveyor", summary="s", payload={"count": 2}
    )
    entry = store.events()[-1]
    assert entry["kind"] == "activity"
    assert entry["data"]["payload"] == {"count": 2}
    with pytest.raises(WorkflowError):
        store.activity("experiment_design.unknown", actor="x", summary="s")
