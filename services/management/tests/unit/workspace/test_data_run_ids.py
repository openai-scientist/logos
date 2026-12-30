from uuid import UUID

from management.workspace.data.store import data_id
from management.workspace.record import core_id, object_id


def test_data_object_ids_preserve_legacy_and_separate_fresh_runs():
    workspace_id = UUID("12345678-1234-4234-8234-123456789abc")
    core = "finding-0123456789abcdef"
    assert data_id(core, workspace_id, 0) == object_id(core, workspace_id)
    first = data_id(core, workspace_id, 10)
    second = data_id(core, workspace_id, 20)
    assert first != second
    assert core_id(first) == core_id(second) == core
